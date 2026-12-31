/*
 * Copyright 2026 DVARA Labs, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.dvarahq.server.v1;

import ch.qos.logback.classic.Level;
import ch.qos.logback.classic.Logger;
import ch.qos.logback.classic.spi.ILoggingEvent;
import ch.qos.logback.core.read.ListAppender;
import com.dvarahq.core.audit.AuditEvent;
import com.dvarahq.core.cost.CostEstimator;
import com.dvarahq.core.exception.GatewayException;
import com.dvarahq.core.model.ChatRequest;
import com.dvarahq.core.model.ContentBlock;
import com.dvarahq.core.model.SseChunk;
import com.dvarahq.core.pii.PiiAction;
import com.dvarahq.core.provider.LlmProvider;
import com.dvarahq.core.resilience.ProviderHealthStatus;
import com.dvarahq.core.routing.ModelPrefixRoutingStrategy;
import com.dvarahq.core.routing.RouteConfig;
import com.dvarahq.core.routing.RoutingEngine;
import com.dvarahq.core.util.JsonMapper;
import com.dvarahq.core.workspace.WorkspaceRepository;
import com.dvarahq.pii.PiiPatternRegistry;
import com.dvarahq.pii.PiiProperties;
import com.dvarahq.pii.RegexPiiDetector;
import com.dvarahq.policy.pii.PiiScanService;
import com.dvarahq.providers.deepseek.DeepSeekProvider;
import com.dvarahq.providers.together.TogetherProvider;
import com.dvarahq.server.TestProviders;
import com.dvarahq.server.metrics.GatewayMetrics;
import com.dvarahq.server.service.ProviderDispatcher;
import com.dvarahq.server.v1.dto.ChatCompletionRequest;
import com.fasterxml.jackson.databind.JsonNode;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import io.micrometer.observation.ObservationRegistry;
import org.junit.jupiter.api.Test;
import org.slf4j.LoggerFactory;
import org.springframework.http.MediaType;
import org.springframework.mock.http.client.MockClientHttpRequest;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.test.web.client.ResponseCreator;
import org.springframework.web.client.RestClient;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Optional;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withServerError;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;

/**
 * A chat request that sends DeepSeek's {@code reasoning_content} back, from the client's JSON to the bytes each
 * provider is sent: the endpoint's own mapping, the real PII check, the real dispatcher and real providers against a
 * stub of their APIs.
 */
class DeepSeekReasoningReplayTest {

    private static final String SSN = "123-45-6789";

    private static final String ANSWER = """
            {"id":"c","object":"chat.completion","created":1,"model":"m",
             "choices":[{"index":0,"message":{"role":"assistant","content":"Hello"},"finish_reason":"stop"}]}
            """;
    private static final String STREAM = """
            data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":"stop"}]}

            data: [DONE]

            """;
    private static final String TOOLS = """
            [{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}]""";
    /** A tool call, its result, the answer after it, which calls no tool, and the next question. */
    private static final String CONVERSATION = """
            [{"role":"user","content":"Rain?"},
             {"role":"assistant","content":%s,%s"tool_calls":[
               {"id":"c1","type":"function","function":{"name":"weather","arguments":"{}"}}]},
             {"role":"tool","tool_call_id":"c1","content":"dry"},
             {"role":"assistant",%s"content":"No."},
             {"role":"user","content":"Tomorrow?"}]""";

    private final List<JsonNode> toDeepSeek = new ArrayList<>();
    private final List<JsonNode> toTogether = new ArrayList<>();
    private final List<AuditEvent> audit = new ArrayList<>();

    private static String thinking(String text) {
        return "\"reasoning_content\":\"" + text + "\",";
    }

    private static ChatRequest request(String model, String messages) throws Exception {
        return ChatCompletionController.toInternal(JsonMapper.instance().readValue(
                "{\"model\":\"" + model + "\",\"messages\":" + messages + ",\"tools\":" + TOOLS + "}",
                ChatCompletionRequest.class));
    }

    private static RestClient.Builder api(List<JsonNode> sent, ResponseCreator answer) {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer.bindTo(builder).build().expect(r -> sent.add(
                JsonMapper.instance().readTree(((MockClientHttpRequest) r).getBodyAsString()))).andRespond(answer);
        return builder;
    }

    private ProviderDispatcher dispatcher(ResponseCreator deepSeek, ResponseCreator together) {
        List<LlmProvider> providers = List.of(
                new DeepSeekProvider(key -> Optional.of("key"), "https://deepseek.test", api(toDeepSeek, deepSeek)),
                new TogetherProvider(key -> Optional.of("key"), "https://together.test", api(toTogether, together)));
        List<RoutingEngine.ResolvedRoute> routes = List.of(
                route("deepseek*", new RouteConfig.FallbackTarget("together", "together/m")),
                route("together*", new RouteConfig.FallbackTarget("deepseek", "deepseek-chat")));
        return new ProviderDispatcher(providers, new RoutingEngine(new ModelPrefixRoutingStrategy(), routes),
                name -> ProviderHealthStatus.HEALTHY, (request, failed, all) -> List.of(),
                new GatewayMetrics(new SimpleMeterRegistry(), Optional::empty), ObservationRegistry.NOOP, null,
                mock(com.dvarahq.core.routing.CanaryMetricsCollector.class),
                TestProviders.of(mock(CostEstimator.class)), (req, resp, latency, route) -> { });
    }

    private static RoutingEngine.ResolvedRoute route(String pattern, RouteConfig.FallbackTarget fallback) {
        return new RoutingEngine.ResolvedRoute(RouteConfig.builder().id(pattern).modelPattern(pattern)
                .strategy(RouteConfig.Strategy.MODEL_PREFIX).providers(List.of()).fallbacks(List.of(fallback)).build(),
                new ModelPrefixRoutingStrategy());
    }

    private static ResponseCreator ok() {
        return withSuccess(ANSWER, MediaType.APPLICATION_JSON);
    }

    private PiiScanService pii(PiiAction action) {
        PiiProperties properties = new PiiProperties();
        properties.setEnabled(true);
        properties.setDefaultAction(action);
        WorkspaceRepository workspaces = mock(WorkspaceRepository.class);
        when(workspaces.findById(any())).thenReturn(Optional.empty());
        return new PiiScanService(new RegexPiiDetector(new PiiPatternRegistry()), null, audit::add, workspaces, properties);
    }

    private static JsonNode json(String text) throws Exception {
        return JsonMapper.instance().readTree(text);
    }

    private static String body(String messages) {
        return "{\"model\":\"deepseek-chat\",\"messages\":" + messages + ",\"tools\":" + TOOLS + "}";
    }

    /** Whole bodies: the field is on the turn with a tool call and on the one without, and nothing else changes. */
    @Test
    void aToolConversationReachesDeepSeekWithItsThinking() throws Exception {
        String messages = CONVERSATION.formatted("\"Looking.\"", thinking("Ask the tool"), thinking("It is dry"));

        dispatcher(ok(), ok()).chat(request("deepseek-chat", messages));

        assertThat(toDeepSeek).containsExactly(json(body(messages)));
        assertThat(toTogether).isEmpty();
    }

    @Test
    void aStreamedToolConversationReachesDeepSeekWithItsThinking() throws Exception {
        String messages = CONVERSATION.formatted("\"Looking.\"", thinking("Ask the tool"), thinking("It is dry"));

        Iterator<SseChunk> chunks = dispatcher(withSuccess(STREAM, MediaType.TEXT_EVENT_STREAM), ok())
                .streamChat(request("deepseek-chat", messages));
        chunks.forEachRemaining(chunk -> { });

        assertThat(toDeepSeek).hasSize(1);
        assertThat(toDeepSeek.getFirst().path("messages")).isEqualTo(json(messages));
    }

    /** A turn that is only a tool call has null or empty content, and goes out as it does without the field. */
    @Test
    void aMessageWithNoTextReachesDeepSeekWithItsThinking() throws Exception {
        for (String content : List.of("null", "\"\"")) {
            toDeepSeek.clear();
            dispatcher(ok(), ok()).chat(request("deepseek-chat",
                    CONVERSATION.formatted(content, thinking("Ask the tool"), thinking("It is dry"))));

            assertThat(toDeepSeek).as(content).containsExactly(json(body(
                    CONVERSATION.formatted("\"\"", thinking("Ask the tool"), thinking("It is dry")))));
        }
    }

    /** What every request without the field was before: the same internal request and the same bytes. */
    @Test
    void aRequestWithoutThinkingIsSentAsItWas() throws Exception {
        String messages = CONVERSATION.formatted("\"Looking.\"", "", "");
        ChatRequest internal = request("deepseek-chat", messages);

        dispatcher(ok(), ok()).chat(internal);

        assertThat(internal.getMessages().get(1).getContent()).containsExactly(new ContentBlock.TextBlock("Looking."));
        assertThat(toDeepSeek).containsExactly(json(body(messages)));
        assertThat(toDeepSeek.toString()).doesNotContain("reasoning");
    }

    /** Only text on an assistant message is thinking; a null, an object or another role's is ignored, as before. */
    @Test
    void anythingElseInTheFieldIsIgnored() throws Exception {
        for (String ignored : List.of("null", "\"\"", "{\"a\":1}", "7")) {
            assertThat(request("deepseek-chat", CONVERSATION.formatted("\"Looking.\"",
                    "\"reasoning_content\":" + ignored + ",", ""))).as(ignored)
                    .isEqualTo(request("deepseek-chat", CONVERSATION.formatted("\"Looking.\"", "", "")));
        }
        assertThat(request("deepseek-chat", "[{\"role\":\"user\"," + thinking("hm") + "\"content\":\"Hi\"}]"))
                .isEqualTo(request("deepseek-chat", "[{\"role\":\"user\",\"content\":\"Hi\"}]"));
    }

    @Test
    void aFallbackProviderIsNotSentTheThinking() throws Exception {
        String messages = CONVERSATION.formatted("\"Looking.\"", thinking("Ask the tool"), thinking("It is dry"));

        dispatcher(withServerError(), ok()).chat(request("deepseek-chat", messages));

        assertThat(toDeepSeek.toString()).contains("Ask the tool");
        assertThat(toTogether).hasSize(1);
        assertThat(toTogether.getFirst().path("messages")).isEqualTo(json(CONVERSATION.formatted("\"Looking.\"", "", "")));
    }

    /** The other way round: what the first provider was not sent is still there for DeepSeek. */
    @Test
    void deepSeekAsTheFallbackIsSentTheThinking() throws Exception {
        String messages = CONVERSATION.formatted("\"Looking.\"", thinking("Ask the tool"), thinking("It is dry"));

        dispatcher(ok(), withServerError()).chat(request("together/m", messages));

        assertThat(toTogether).hasSize(1);
        assertThat(toTogether.toString()).doesNotContain("reasoning_content");
        assertThat(toDeepSeek).containsExactly(json(body(messages)));
    }

    /** Redacted, it still reaches DeepSeek as thinking; neither way is the raw text logged, audited or quoted. */
    @Test
    void personalDataInTheThinkingIsRedactedOrRefused_andNeverLogged() throws Exception {
        ChatRequest internal = request("deepseek-chat",
                CONVERSATION.formatted("\"Looking.\"", thinking("Private: the SSN is " + SSN), ""));
        Logger root = (Logger) LoggerFactory.getLogger(Logger.ROOT_LOGGER_NAME);
        Logger ours = (Logger) LoggerFactory.getLogger("com.dvarahq");
        Level before = ours.getLevel();
        ListAppender<ILoggingEvent> logged = new ListAppender<>();
        logged.start();
        root.addAppender(logged);
        ours.setLevel(Level.DEBUG);
        try {
            dispatcher(ok(), ok()).chat(pii(PiiAction.REDACT).enforceRequest(internal, "w"));
            assertThatThrownBy(() -> pii(PiiAction.BLOCK).enforceRequest(internal, "w"))
                    .isInstanceOf(GatewayException.class).hasMessageContaining("PII detected")
                    .hasMessageNotContaining(SSN).hasMessageNotContaining("Private");
        } finally {
            ours.setLevel(before);
            root.detachAppender(logged);
        }

        assertThat(toDeepSeek).containsExactly(json(body(CONVERSATION.formatted("\"Looking.\"",
                thinking("Private: the SSN is [REDACTED_SSN]"), ""))));
        assertThat(audit).extracting(AuditEvent::eventType).containsExactly("PII_REDACTED", "PII_DETECTED");
        assertThat(audit.toString()).doesNotContain(SSN).doesNotContain("Private");
        assertThat(logged.list).extracting(ILoggingEvent::getFormattedMessage)
                .noneMatch(m -> m.contains(SSN) || m.contains("Private"));
    }
}
