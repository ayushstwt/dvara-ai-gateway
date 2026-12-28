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

import com.dvarahq.core.audit.AuditWriter;
import com.dvarahq.core.cache.ResponseCache;
import com.dvarahq.core.cost.CostCalculationService;
import com.dvarahq.core.cost.CostEstimator;
import com.dvarahq.core.filter.FilterContext;
import com.dvarahq.core.filter.RequestPipeline;
import com.dvarahq.core.guardrail.GuardrailAction;
import com.dvarahq.core.guardrail.GuardrailCategory;
import com.dvarahq.core.guardrail.GuardrailDetection;
import com.dvarahq.core.guardrail.GuardrailDetector;
import com.dvarahq.core.guardrail.GuardrailScanResult;
import com.dvarahq.core.guardrail.StreamingResponseEnforcer;
import com.dvarahq.core.model.ChatRequest;
import com.dvarahq.core.model.ChatResponse;
import com.dvarahq.core.model.ContentBlock;
import com.dvarahq.core.model.SseChunk;
import com.dvarahq.core.model.ThinkingDelta;
import com.dvarahq.core.model.ToolCallDelta;
import com.dvarahq.core.pii.PiiAction;
import com.dvarahq.core.pii.PiiEnforcer;
import com.dvarahq.core.provider.LlmProvider;
import com.dvarahq.core.ratelimit.RateLimiter;
import com.dvarahq.core.routing.PriorityAdmissionController;
import com.dvarahq.core.secret.SecretProvider;
import com.dvarahq.core.util.JsonMapper;
import com.dvarahq.core.workspace.WorkspaceRepository;
import com.dvarahq.pii.PiiPatternRegistry;
import com.dvarahq.pii.RegexPiiDetector;
import com.dvarahq.policy.guardrail.GuardrailProperties;
import com.dvarahq.policy.guardrail.GuardrailScanService;
import com.dvarahq.pii.PiiProperties;
import com.dvarahq.policy.pii.PiiScanService;
import com.dvarahq.policy.streaming.StreamingResponseEnforcerImpl;
import com.dvarahq.providers.anthropic.AnthropicProvider;
import com.dvarahq.providers.together.TogetherProvider;
import com.dvarahq.server.config.TestMetricsConfig;
import com.dvarahq.server.service.ProviderDispatcher;
import com.dvarahq.server.service.ProviderShapes;
import com.fasterxml.jackson.databind.JsonNode;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.webmvc.test.autoconfigure.WebMvcTest;
import org.springframework.context.annotation.Import;
import org.springframework.http.MediaType;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.test.web.client.RequestMatcher;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;
import org.springframework.web.client.RestClient;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.anything;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.content;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/**
 * The model's thinking on {@code /v1/chat/completions}, from the upstream's bytes to the client's: a real provider
 * against a stub of its API, and the real PII, guardrail and streaming enforcement between it and the controller.
 */
@WebMvcTest(ChatCompletionController.class)
@Import(TestMetricsConfig.class)
class ThinkingOnChatCompletionsTest {

    private static final String SSN = "123-45-6789";
    private static final String BANNED = "forbidden plan";

    @Autowired MockMvc mockMvc;

    @MockitoBean ProviderDispatcher dispatcher;
    @MockitoBean RequestPipeline requestPipeline;
    @MockitoBean ResponseCache responseCache;
    @MockitoBean com.dvarahq.core.metering.TokenUsageRepository tokenUsageRepository;
    @MockitoBean CostCalculationService costCalculationService;
    @MockitoBean CostEstimator costEstimator;
    @MockitoBean PiiEnforcer piiEnforcer;
    @MockitoBean RateLimiter rateLimiter;
    @MockitoBean StreamingResponseEnforcer streamingResponseEnforcer;
    @MockitoBean AuditWriter auditWriter;
    @MockitoBean PriorityAdmissionController priorityAdmissionController;
    @MockitoBean com.dvarahq.core.metering.WorkspaceUsageListener usageListener;
    @MockitoBean com.dvarahq.core.metering.CallOutcomeListener outcomeListener;

    private final PiiProperties pii = new PiiProperties();
    private final GuardrailProperties guardrails = new GuardrailProperties();

    @BeforeEach
    void setUp() {
        pii.setEnabled(false);
        guardrails.setEnabled(false);
        WorkspaceRepository workspaces = mock(WorkspaceRepository.class);
        when(workspaces.findById(any())).thenReturn(Optional.empty());
        RegexPiiDetector piiDetector = new RegexPiiDetector(new PiiPatternRegistry());
        GuardrailDetector guardrailDetector = new BannedPhrase();
        PiiScanService piiScan = new PiiScanService(piiDetector, null, auditWriter, workspaces, pii);
        GuardrailScanService guardrailScan =
                new GuardrailScanService(guardrailDetector, auditWriter, workspaces, guardrails);

        when(responseCache.get(any())).thenReturn(Optional.empty());
        when(requestPipeline.preDispatch(any(ChatRequest.class), any(FilterContext.class)))
                .thenAnswer(inv -> inv.getArgument(0));
        when(requestPipeline.postDispatch(any(ChatRequest.class), any(ChatResponse.class), any(FilterContext.class)))
                .thenAnswer(inv -> piiScan.enforceResponse(
                        guardrailScan.enforceResponse(inv.<ChatResponse>getArgument(1), "w"), "w"));
        when(piiEnforcer.stripForCache(any(ChatRequest.class), any())).thenAnswer(i -> i.getArgument(0));
        when(piiEnforcer.detokenizeResponse(any(ChatResponse.class), any(ChatRequest.class), any()))
                .thenAnswer(i -> i.getArgument(0));
        // Built per stream: it reads the settings once, when it is made, and a test sets them after this.
        when(streamingResponseEnforcer.wrap(any(), any(), any())).thenAnswer(i -> new StreamingResponseEnforcerImpl(
                piiDetector, guardrailDetector, auditWriter, workspaces, pii, guardrails)
                .wrap(i.getArgument(0), i.getArgument(1), i.getArgument(2)));
    }

    // -------- OpenAI-compatible hosts --------

    @Test
    void reasoningContentReachesTheClient_plain() throws Exception {
        for (String fields : List.of("\"reasoning_content\":\"Let me think\"", "\"reasoning\":\"Let me think\"",
                "\"reasoning_content\":\"Let me think\",\"reasoning\":\"Let me think\"")) {
            together(hostAnswer(fields), MediaType.APPLICATION_JSON, anything());

            JsonNode message = message(plain("{\"role\":\"user\",\"content\":\"Hi\"}"));

            assertThat(message.path("reasoning_content").asText()).as(fields).isEqualTo("Let me think");
            assertThat(message.path("content").asText()).isEqualTo("Hello");
        }
    }

    @Test
    void reasoningContentReachesTheClient_streamed() throws Exception {
        together(hostStream("Let me", " think"), MediaType.TEXT_EVENT_STREAM, anything());

        List<JsonNode> chunks = stream();

        assertThat(joined(chunks, "reasoning_content")).isEqualTo("Let me think");
        assertThat(joined(chunks, "content")).isEqualTo("Hello");
    }

    @Test
    void piiInThinkingIsRedacted_plain() throws Exception {
        redactPii();
        together(hostAnswer("\"reasoning_content\":\"The SSN is " + SSN + " here\""), MediaType.APPLICATION_JSON,
                anything());

        String body = plain("{\"role\":\"user\",\"content\":\"Hi\"}");

        assertThat(body).doesNotContain(SSN);
        assertThat(message(body).path("reasoning_content").asText()).contains("[REDACTED_").contains("The SSN is");
        assertThat(message(body).path("content").asText()).isEqualTo("Hello");
    }

    /** The value is split across two chunks, so neither holds anything to find. */
    @Test
    void piiInThinkingIsRedacted_streamedAcrossChunks() throws Exception {
        redactPii();
        together(hostStream("The SSN is 123-4", "5-6789 here"), MediaType.TEXT_EVENT_STREAM, anything());

        List<JsonNode> chunks = stream();

        assertThat(joined(chunks, "reasoning_content")).contains("[REDACTED_").contains("The SSN is")
                .doesNotContain("123-4").doesNotContain("5-6789");
        assertThat(joined(chunks, "content")).isEqualTo("Hello");
    }

    @Test
    void aGuardrailBlocksThinking_plain() throws Exception {
        blockBannedPhrase();
        together(hostAnswer("\"reasoning\":\"The " + BANNED + " is\""), MediaType.APPLICATION_JSON, anything());

        String body = mockMvc.perform(chat("{\"role\":\"user\",\"content\":\"Hi\"}", false)).andReturn()
                .getResponse().getContentAsString();

        assertThat(body).containsIgnoringCase("guardrail_blocked").doesNotContain("Hello");
    }

    @Test
    void aGuardrailBlocksThinking_streamedAcrossChunks() throws Exception {
        blockBannedPhrase();
        together(hostStream("The forbid", "den plan is"), MediaType.TEXT_EVENT_STREAM, anything());

        List<JsonNode> chunks = stream();

        assertThat(joined(chunks, "reasoning_content")).isEmpty();
        assertThat(joined(chunks, "content")).isEmpty();
        assertThat(chunks.getLast().at("/choices/0/finish_reason").asText()).isEqualTo("content_filter");
    }

    /** The earlier answer goes back with its thinking, under either name, and the host is sent only the answer. */
    @Test
    void anEarlierAnswerWithThinkingIsAccepted() throws Exception {
        for (String field : List.of("reasoning_content", "reasoning")) {
            together(hostAnswer("\"reasoning_content\":\"Again\""), MediaType.APPLICATION_JSON, content().json("""
                    {"model": "m", "messages": [{"role": "user", "content": "Hi"},
                      {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "And now?"}]}
                    """, org.springframework.test.json.JsonCompareMode.STRICT));

            String body = plain("""
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello", "%s": "Let me think"},
                    {"role": "user", "content": "And now?"}""".formatted(field));

            assertThat(message(body).path("reasoning_content").asText()).isEqualTo("Again");
        }
    }

    /** Whole objects, so a field added for thinking cannot appear, not even as a null. */
    @Test
    void anAnswerWithoutThinkingIsExactlyWhatItWas() throws Exception {
        together(hostAnswer("\"refusal\":null"), MediaType.APPLICATION_JSON, anything());
        assertThat(message(plain("{\"role\":\"user\",\"content\":\"Hi\"}")).toString())
                .isEqualTo("{\"role\":\"assistant\",\"content\":\"Hello\"}");

        together("""
                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"Hello"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

                data: [DONE]

                """, MediaType.TEXT_EVENT_STREAM, anything());
        assertThat(stream()).extracting(c -> c.at("/choices/0").toString()).containsExactly(
                "{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello\"}}",
                "{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}");
    }

    /** The last chunk is written in parts when a custom call is held; its thinking goes out in one of them. */
    @Test
    void thinkingOnTheLastChunkOfAHeldCustomCallIsSentOnce() throws Exception {
        when(dispatcher.streamChat(any())).thenReturn(List.of(
                SseChunk.builder().id("c").model("m").toolCalls(List.of(
                        ToolCallDelta.open(0, "call_1", "apply_patch", "{\"input\":\"x"))).build(),
                SseChunk.builder().id("c").model("m").thinking(ThinkingDelta.text(0, "Done")).toolCalls(List.of(
                        ToolCallDelta.arguments(0, "\"}"))).finishReason("tool_calls").done(true).build()).iterator());

        List<JsonNode> chunks = stream(
                ", \"tools\": [{\"type\": \"custom\", \"custom\": {\"name\": \"apply_patch\"}}]");

        assertThat(joined(chunks, "reasoning_content")).isEqualTo("Done");
    }

    // -------- Claude --------

    @Test
    void claudesThinkingIsRedacted_andItsSignatureIsNotShown_plain() throws Exception {
        redactPii();
        claude("""
                {"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-5","stop_reason":"end_turn",
                 "content":[{"type":"thinking","thinking":"The SSN is %s here","signature":"SIGNED"},
                            {"type":"redacted_thinking","data":"OPAQUE"},{"type":"text","text":"Hello"}],
                 "usage":{"input_tokens":3,"output_tokens":5}}
                """.formatted(SSN), MediaType.APPLICATION_JSON);

        String body = plain("{\"role\":\"user\",\"content\":\"Hi\"}");

        assertThat(message(body).path("reasoning_content").asText()).contains("[REDACTED_").contains("The SSN is");
        assertThat(message(body).path("content").asText()).isEqualTo("Hello");
        assertThat(body).doesNotContain(SSN).doesNotContain("SIGNED").doesNotContain("OPAQUE")
                .doesNotContain("signature");
    }

    /** With the rule on, when the stream is held, and with it off, when each chunk goes straight out. */
    @Test
    void claudesThinkingIsRedacted_andItsSignatureIsNotShown_streamed() throws Exception {
        String upstream = """
                event: message_start
                data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":3,"output_tokens":0}}}

                event: content_block_start
                data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}

                event: content_block_delta
                data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"The SSN is 123-4"}}

                event: content_block_delta
                data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"5-6789 here"}}

                event: content_block_delta
                data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"SIGNED"}}

                event: content_block_stop
                data: {"type":"content_block_stop","index":0}

                event: content_block_start
                data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}

                event: content_block_delta
                data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello"}}

                event: content_block_stop
                data: {"type":"content_block_stop","index":1}

                event: message_delta
                data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}

                event: message_stop
                data: {"type":"message_stop"}

                """;
        claude(upstream, MediaType.TEXT_EVENT_STREAM);
        List<JsonNode> open = stream();
        assertThat(joined(open, "reasoning_content")).isEqualTo("The SSN is " + SSN + " here");
        assertThat(open.toString()).doesNotContain("SIGNED").doesNotContain("signature");

        redactPii();
        claude(upstream, MediaType.TEXT_EVENT_STREAM);
        List<JsonNode> held = stream();
        assertThat(joined(held, "reasoning_content")).contains("[REDACTED_").contains("The SSN is")
                .doesNotContain("123-4").doesNotContain("5-6789");
        assertThat(joined(held, "content")).isEqualTo("Hello");
        assertThat(held.toString()).doesNotContain("SIGNED").doesNotContain("signature");
    }

    // -------- helpers --------

    private void redactPii() {
        pii.setEnabled(true);
        pii.setDefaultAction(PiiAction.REDACT);
    }

    private void blockBannedPhrase() {
        guardrails.setEnabled(true);
        guardrails.setDefaultAction(GuardrailAction.BLOCK);
    }

    private static String hostAnswer(String thinkingFields) {
        return """
                {"id":"c","object":"chat.completion","created":1,"model":"m",
                 "choices":[{"index":0,"message":{"role":"assistant","content":"Hello",%s},"finish_reason":"stop"}],
                 "usage":{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8}}
                """.formatted(thinkingFields);
    }

    private static String hostStream(String first, String second) {
        return """
                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"%s"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"reasoning_content":"%s"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"Hello"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

                data: [DONE]

                """.formatted(first, second);
    }

    private void together(String answer, MediaType type, RequestMatcher sent) {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer.bindTo(builder).build().expect(sent).andRespond(withSuccess(answer, type));
        SecretProvider secrets = key -> Optional.of("key");
        serve(new TogetherProvider(secrets, "https://host.test/v1", builder));
    }

    private void claude(String answer, MediaType type) {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer.bindTo(builder).build().expect(anything()).andRespond(withSuccess(answer, type));
        serve(new AnthropicProvider(key -> Optional.of("key"), "https://claude.test", builder));
    }

    private void serve(LlmProvider provider) {
        doAnswer(i -> provider.chat(ProviderShapes.forProvider(provider, i.getArgument(0))))
                .when(dispatcher).chat(any());
        doAnswer(i -> provider.streamChat(ProviderShapes.forProvider(provider, i.getArgument(0))))
                .when(dispatcher).streamChat(any());
    }

    private static org.springframework.test.web.servlet.request.MockHttpServletRequestBuilder chat(
            String messages, boolean stream) {
        return chat(messages, stream, "");
    }

    private static org.springframework.test.web.servlet.request.MockHttpServletRequestBuilder chat(
            String messages, boolean stream, String more) {
        return post("/v1/chat/completions").contentType(MediaType.APPLICATION_JSON).content(
                "{\"model\": \"together/m\", \"stream\": " + stream + ", \"messages\": [" + messages + "]" + more + "}");
    }

    private String plain(String messages) throws Exception {
        return mockMvc.perform(chat(messages, false)).andExpect(status().isOk()).andReturn()
                .getResponse().getContentAsString();
    }

    private static JsonNode message(String body) throws Exception {
        return JsonMapper.instance().readTree(body).at("/choices/0/message");
    }

    private List<JsonNode> stream() throws Exception {
        return stream("");
    }

    private List<JsonNode> stream(String more) throws Exception {
        MvcResult started = mockMvc.perform(chat("{\"role\":\"user\",\"content\":\"Hi\"}", true, more))
                .andExpect(request().asyncStarted()).andReturn();
        String body = mockMvc.perform(asyncDispatch(started)).andExpect(status().isOk()).andReturn()
                .getResponse().getContentAsString();
        List<JsonNode> chunks = new ArrayList<>();
        for (String line : body.split("\n")) {
            if (line.startsWith("data:") && !line.contains("[DONE]")) {
                chunks.add(JsonMapper.instance().readTree(line.substring(5)));
            }
        }
        assertThat(body).contains("[DONE]");
        return chunks;
    }

    /** One field of every delta, in order. */
    private static String joined(List<JsonNode> chunks, String field) {
        StringBuilder out = new StringBuilder();
        chunks.forEach(c -> out.append(c.at("/choices/0/delta").path(field).asText("")));
        return out.toString();
    }

    /** Finds one phrase, in any text it is given. */
    private static final class BannedPhrase implements GuardrailDetector {

        @Override
        public GuardrailScanResult scan(String text, String workspaceId) {
            return text == null || !text.contains(BANNED) ? GuardrailScanResult.EMPTY
                    : new GuardrailScanResult(List.of(new GuardrailDetection(
                            GuardrailCategory.INJECTION, "banned", BANNED, 1.0, 1.0, "banned")), text);
        }

        @Override
        public List<GuardrailScanResult> scanRequest(ChatRequest request, String workspaceId) {
            return List.of();
        }

        @Override
        public List<GuardrailScanResult> scanResponse(ChatResponse response, String workspaceId) {
            return response.getChoices().stream().flatMap(c -> c.getMessage().getContent().stream())
                    .filter(ContentBlock.TextBlock.class::isInstance)
                    .map(b -> scan(((ContentBlock.TextBlock) b).text(), workspaceId)).toList();
        }
    }
}
