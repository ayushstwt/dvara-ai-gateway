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

import com.dvarahq.core.exception.GatewayException;
import com.dvarahq.core.model.ChatRequest;
import com.dvarahq.core.model.ChatResponse;
import com.dvarahq.core.model.MultimodalMessage;
import com.dvarahq.core.model.SseChunk;
import com.dvarahq.core.model.ToolCall;
import com.dvarahq.core.model.ToolCallDelta;
import com.dvarahq.core.provider.LlmProvider;
import com.dvarahq.core.util.JsonMapper;
import com.dvarahq.providers.azureopenai.AzureOpenAiProvider;
import com.dvarahq.providers.openai.OpenAiProvider;
import com.dvarahq.server.v1.dto.ChatCompletionRequest;
import com.fasterxml.jackson.databind.JsonNode;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.mock.http.client.MockClientHttpRequest;
import org.springframework.test.web.client.ExpectedCount;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.RestClient;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Optional;
import java.util.Set;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.anything;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withStatus;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;

/**
 * A chat request with tools that names no reasoning effort, on a route to OpenAI or Azure OpenAI. It goes to Chat
 * Completions. A model that reasons by default refuses it there, and only then does it go to the Responses API, with
 * no {@code reasoning}, and mean there what it means on Chat Completions. Any other model, any other refusal and a
 * request that names an effort are sent and read as they were before.
 */
class ChatToolsWithoutEffortTest {

    private static final String OPENAI_RESPONSES = "https://api.openai.com/v1/responses";
    private static final String OPENAI_CHAT = "https://api.openai.com/v1/chat/completions";
    private static final String AZURE_RESPONSES = "https://res.openai.azure.com/openai/v1/responses";

    private static final String TOOL = """
            {"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}""";
    private static final String PATCH = """
            {"type":"custom","custom":{"name":"apply_patch"}}""";
    /** A turn that called both tools, and their results. */
    private static final String TOOL_TURN = """
            {"role":"user","content":"Go"},
            {"role":"assistant","content":null,"tool_calls":[
              {"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\\"q\\":\\"a\\"}"}},
              {"id":"call_2","type":"custom","custom":{"name":"apply_patch","input":"*** Begin"}}]},
            {"role":"tool","tool_call_id":"call_1","content":"found"},
            {"role":"tool","tool_call_id":"call_2","content":"patched"}""";

    /** One call the stub received. */
    private record Sent(String url, JsonNode body) {
    }

    /** What the stub of the provider answers a call with. */
    private interface Upstream {
        String answer(JsonNode body, boolean stream);
    }

    private static final String DEFAULT_REASONING_REFUSAL =
            "On this model, function tools conflict with the default 'reasoning_effort' in Chat Completions.";

    private final List<Sent> sent = new ArrayList<>();
    /** What Chat Completions answers a reasoning model's tools with when no effort is named. */
    private HttpStatus refusalStatus = HttpStatus.BAD_REQUEST;
    private String refusal = DEFAULT_REASONING_REFUSAL;
    /** Whether the host has the Responses API. */
    private boolean hasResponses = true;
    private Upstream upstream = (body, stream) -> stream ? sse(message("Hi")) : response("completed", message("Hi"), "");

    /**
     * A stub of both APIs. On Chat Completions it refuses a reasoning model's tools when no effort is named, in
     * OpenAI's words, and answers anything else.
     */
    private void stub(RestClient.Builder builder) {
        MockRestServiceServer.bindTo(builder).build().expect(ExpectedCount.manyTimes(), anything()).andRespond(request -> {
            JsonNode body = JsonMapper.instance().readTree(((MockClientHttpRequest) request).getBodyAsString());
            String url = request.getURI().toString();
            sent.add(new Sent(url, body));
            boolean stream = body.path("stream").asBoolean(false);
            MediaType type = stream ? MediaType.TEXT_EVENT_STREAM : MediaType.APPLICATION_JSON;
            if (url.endsWith("/responses") && !hasResponses) {
                return withStatus(HttpStatus.NOT_FOUND).contentType(MediaType.APPLICATION_JSON)
                        .body("{\"error\":{\"message\":\"Resource not found\",\"code\":\"404\"}}").createResponse(request);
            }
            if (url.endsWith("/responses")) {
                return withSuccess(upstream.answer(body, stream), type).createResponse(request);
            }
            boolean reasons = url.contains("luna") || body.path("model").asText("").contains("luna");
            if (reasons && body.has("tools") && !body.has("reasoning_effort")) {
                return withStatus(refusalStatus).contentType(MediaType.APPLICATION_JSON).body("""
                        {"error":{"message":"%s","type":"invalid_request_error"}}
                        """.formatted(refusal)).createResponse(request);
            }
            return withSuccess(stream ? """
                    data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":"stop"}]}

                    data: [DONE]

                    """ : """
                    {"id":"c","object":"chat.completion","created":1,"model":"m",
                     "choices":[{"index":0,"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}]}
                    """, type).createResponse(request);
        });
    }

    private LlmProvider openai() {
        RestClient.Builder builder = RestClient.builder();
        stub(builder);
        return new OpenAiProvider(key -> Optional.of("test-key"), "https://api.openai.com/v1", builder);
    }

    private LlmProvider azure() {
        RestClient.Builder builder = RestClient.builder();
        stub(builder);
        return new AzureOpenAiProvider(key -> Optional.of("test-key"), "https://res.openai.azure.com/openai", builder);
    }

    // The provider's answers -------------------------------------------------------------------

    private static String message(String text) {
        return """
                {"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"%s","annotations":[]}]}"""
                .formatted(text);
    }

    private static String call(int n) {
        return """
                {"type":"function_call","id":"fc_%d","call_id":"call_%d","name":"lookup","arguments":"{\\"q\\":\\"%d\\"}","status":"completed"}"""
                .formatted(n, n, n);
    }

    private static String response(String status, String item, String more) {
        return """
                {"id":"resp_1","object":"response","created_at":1,"status":"%s","model":"served-model-2026",%s
                 "output":[{"type":"reasoning","id":"rs_1","summary":[]}%s],
                 "usage":{"input_tokens":100,"input_tokens_details":{"cached_tokens":60,"cache_write_tokens":7},
                          "output_tokens":20,"output_tokens_details":{"reasoning_tokens":9},"total_tokens":120}}"""
                .formatted(status, more, item.isEmpty() ? "" : "," + item).replace("\n", "");
    }

    private static String event(String data) {
        return "data: " + data.replace("\n", "") + "\n\n";
    }

    /** One output item as a stream. */
    private static String sse(String item) {
        JsonNode node = json(item);
        String body = event("{\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"served-model-2026\",\"status\":\"in_progress\"}}");
        if ("message".equals(node.path("type").asText())) {
            body += event("{\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"delta\":"
                    + node.at("/content/0/text") + "}");
        } else {
            body += event("{\"type\":\"response.output_item.added\",\"item\":" + item + "}")
                    + event("{\"type\":\"response.function_call_arguments.delta\",\"item_id\":" + node.path("id")
                            + ",\"delta\":" + node.path("arguments") + "}")
                    + event("{\"type\":\"response.output_item.done\",\"item\":" + item + "}");
        }
        return body + event("{\"type\":\"response.completed\",\"response\":" + response("completed", item, "") + "}");
    }

    // The client's side ------------------------------------------------------------------------

    private static JsonNode json(String text) {
        try {
            return JsonMapper.instance().readTree(text);
        } catch (Exception e) {
            throw new IllegalArgumentException(text, e);
        }
    }

    private static ChatRequest chat(String model, String tools, String messages, String more) {
        try {
            return ChatCompletionController.toInternal(JsonMapper.instance().readValue("""
                    {"model":"%s","tools":[%s],"messages":[%s]%s}""".formatted(model, tools, messages, more),
                    ChatCompletionRequest.class));
        } catch (Exception e) {
            throw new IllegalArgumentException(e);
        }
    }

    private static ChatRequest chat(String more) {
        return chat("gpt-6-luna", TOOL, "{\"role\":\"user\",\"content\":\"Hi\"}", more);
    }

    private static List<SseChunk> read(Iterator<SseChunk> stream) {
        List<SseChunk> chunks = new ArrayList<>();
        stream.forEachRemaining(chunks::add);
        return chunks;
    }

    /** Sends the request whole or streamed, and gives what the provider was sent. */
    private Sent send(LlmProvider provider, ChatRequest request, boolean stream) {
        call(provider, request, stream);
        assertThat(sent).hasSize(1);
        return sent.get(0);
    }

    /** Sends a request the model refuses on Chat Completions, and gives what the Responses API was then sent. */
    private Sent moved(LlmProvider provider, ChatRequest request, boolean stream) {
        call(provider, request, stream);
        assertThat(sent).hasSize(2);
        assertThat(sent.get(0).url()).contains("/chat/completions");
        return sent.get(1);
    }

    private static void call(LlmProvider provider, ChatRequest request, boolean stream) {
        if (stream) {
            read(provider.streamChat(request.toBuilder().stream(true).build()));
        } else {
            provider.chat(request);
        }
    }

    // Who moves, and who does not --------------------------------------------------------------

    /** Every model that takes tools on Chat Completions is sent there and nowhere else, on both providers. */
    @ParameterizedTest
    @CsvSource({"false,false", "false,true", "true,false", "true,true"})
    void aModelThatTakesTools_staysOnChatCompletions(boolean onAzure, boolean stream) {
        LlmProvider provider = onAzure ? azure() : openai();
        ChatRequest request = chat(onAzure ? "azure/my-gpt" : "gpt-4.1", TOOL + "," + PATCH, TOOL_TURN, ",\"user\":\"u-1\"");
        call(provider, request, stream);
        call(provider, request, stream);

        assertThat(sent).hasSize(2).allSatisfy(call -> {
            assertThat(call.url()).contains("/chat/completions");
            assertThat(call.body().at("/tools/0/function").has("strict")).isFalse();
            assertThat(call.body().path("user").asText()).isEqualTo("u-1");
            assertThat(call.body().has("reasoning_effort")).isFalse();
        });
    }

    /** The refusal is paid for once per model: its next requests go straight to the Responses API. */
    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void aModelThatRefusedOnce_isNotAskedAgain_andNoOtherModelMoves(boolean stream) {
        LlmProvider provider = openai();
        call(provider, chat(""), stream);
        call(provider, chat(""), !stream);
        call(provider, chat("gpt-4.1", TOOL, "{\"role\":\"user\",\"content\":\"Hi\"}", ""), stream);
        call(provider, chat(",\"reasoning_effort\":\"none\""), stream);

        assertThat(sent).extracting(Sent::url)
                .containsExactly(OPENAI_CHAT, OPENAI_RESPONSES, OPENAI_RESPONSES, OPENAI_CHAT, OPENAI_CHAT);
    }

    /** OpenAI's words with no effort named, and its words for a named one. */
    @ParameterizedTest
    @ValueSource(strings = {DEFAULT_REASONING_REFUSAL,
            "Function tools with reasoning_effort are not supported for gpt-6-luna in /v1/chat/completions. To use "
                    + "function tools, use /v1/responses or set reasoning_effort to 'none'."})
    void bothOfOpenAisWordings_moveTheRequest(String words) {
        refusal = words;
        assertThat(moved(openai(), chat(""), false).url()).isEqualTo(OPENAI_RESPONSES);
    }

    @ParameterizedTest
    @CsvSource(delimiter = '|', value = {
            "BAD_REQUEST           | Invalid schema for function 'lookup'",
            "BAD_REQUEST           | Invalid value for reasoning_effort",
            "TOO_MANY_REQUESTS     | Rate limit reached for tools and reasoning_effort",
            "INTERNAL_SERVER_ERROR | tools reasoning_effort"})
    void anyOtherRefusal_reachesTheCaller_andNothingMoves(HttpStatus status, String words) {
        refusalStatus = status;
        refusal = words;
        LlmProvider provider = openai();

        for (boolean stream : new boolean[] {false, true}) {
            assertThatThrownBy(() -> call(provider, chat(""), stream)).isInstanceOfSatisfying(GatewayException.class,
                    e -> assertThat(e.getUpstreamStatus()).isEqualTo(status.value()));
        }
        assertThat(sent).extracting(Sent::url).containsExactly(OPENAI_CHAT, OPENAI_CHAT);
    }

    /** A proxy, or an Azure region or deployment, without the API: the caller reads why the model refused. */
    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void aHostWithNoResponsesApi_givesTheModelsOwnRefusal_andIsNotRemembered(boolean stream) {
        hasResponses = false;
        LlmProvider provider = openai();

        for (int i = 0; i < 2; i++) {
            assertThatThrownBy(() -> call(provider, chat(""), stream)).isInstanceOfSatisfying(GatewayException.class, e -> {
                assertThat(e.getCode()).isEqualTo("PROVIDER_REJECTED_REQUEST");
                assertThat(e).hasMessageContaining(DEFAULT_REASONING_REFUSAL);
            });
        }
        assertThat(sent).extracting(Sent::url)
                .containsExactly(OPENAI_CHAT, OPENAI_RESPONSES, OPENAI_CHAT, OPENAI_RESPONSES);
    }

    // What the Responses API is sent -----------------------------------------------------------

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void toolsAndNoEffort_goToResponses_withNoReasoning(boolean stream) {
        Sent call = moved(openai(), chat("""
                ,"max_tokens":500,"temperature":0.5,"top_p":0.9,"user":"u-1","prompt_cache_key":"k-1","tool_choice":"auto\""""), stream);

        assertThat(call.url()).isEqualTo(OPENAI_RESPONSES);
        assertThat(call.body()).isEqualTo(json("""
                {"model":"gpt-6-luna","input":[{"role":"user","content":[{"type":"input_text","text":"Hi"}]}],
                 "tools":[{"type":"function","name":"lookup","strict":false,
                           "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}],
                 "tool_choice":"auto","max_output_tokens":500,"temperature":0.5,"top_p":0.9,
                 "prompt_cache_key":"k-1","safety_identifier":"u-1","store":false,"stream":%s}""".formatted(stream)));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void onAzureToo_withTheDeploymentAsTheModel(boolean stream) {
        Sent call = moved(azure(), chat("azure/my-luna", TOOL, "{\"role\":\"user\",\"content\":\"Hi\"}", ""), stream);

        assertThat(call.url()).isEqualTo(AZURE_RESPONSES);
        assertThat(call.body().path("model").asText()).isEqualTo("my-luna");
        assertThat(call.body().has("reasoning")).isFalse();
        assertThat(call.body().at("/tools/0/strict").isBoolean()).isTrue();
        assertThat(call.body().at("/tools/0/strict").asBoolean()).isFalse();
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void aStrictTheCallerSet_isSentAsSet(boolean strict) {
        String tool = TOOL.replace("\"name\":\"lookup\",", "\"name\":\"lookup\",\"strict\":" + strict + ",");
        Sent call = moved(openai(), chat("gpt-6-luna", tool, "{\"role\":\"user\",\"content\":\"Hi\"}", ""), false);

        assertThat(call.url()).isEqualTo(OPENAI_RESPONSES);
        assertThat(call.body().at("/tools/0/strict").asBoolean()).isEqualTo(strict);
    }

    @Test
    void aCustomToolsResult_isSentAsOne_andHasNoStrict() {
        Sent call = moved(openai(), chat("gpt-6-luna", TOOL + "," + PATCH, TOOL_TURN, ""), false);

        assertThat(call.body().path("input")).isEqualTo(json("""
                [{"role":"user","content":[{"type":"input_text","text":"Go"}]},
                 {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{\\"q\\":\\"a\\"}"},
                 {"type":"custom_tool_call","call_id":"call_2","name":"apply_patch","input":"*** Begin"},
                 {"type":"function_call_output","call_id":"call_1","output":"found"},
                 {"type":"custom_tool_call_output","call_id":"call_2","output":"patched"}]"""));
        assertThat(call.body().at("/tools/1")).isEqualTo(json("{\"type\":\"custom\",\"name\":\"apply_patch\"}"));
    }

    @Test
    void toolChoices_takeTheResponsesShape() {
        LlmProvider provider = openai();
        provider.chat(chat(",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}"));
        provider.chat(chat("gpt-6-luna", TOOL + "," + PATCH, "{\"role\":\"user\",\"content\":\"Hi\"}", """
                ,"tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"required","tools":[
                   {"type":"function","function":{"name":"lookup"}},{"type":"custom","custom":{"name":"apply_patch"}}]}}"""));

        assertThat(sent).hasSize(3);
        assertThat(sent.get(1).body().path("tool_choice")).isEqualTo(json("{\"type\":\"function\",\"name\":\"lookup\"}"));
        assertThat(sent.get(2).body().path("tool_choice")).isEqualTo(json("""
                {"type":"allowed_tools","mode":"required","tools":[
                  {"type":"function","name":"lookup"},{"type":"custom","name":"apply_patch"}]}"""));
    }

    @Test
    void aResponseFormat_isTheTextFormat_withItsStrictAsOnChatCompletions() {
        Sent call = moved(openai(), chat("""
                ,"response_format":{"type":"json_schema","json_schema":{"name":"out","schema":{"type":"object"}}}"""), false);

        assertThat(call.body().path("text")).isEqualTo(json("""
                {"format":{"type":"json_schema","name":"out","strict":false,"schema":{"type":"object"}}}"""));
    }

    // What stays on Chat Completions -----------------------------------------------------------

    @ParameterizedTest
    @CsvSource(delimiter = '|', value = {
            "stop              | [\"END\"]", "seed | 7", "frequency_penalty | 0.5", "presence_penalty | 0.0"})
    void aFieldResponsesHasNoPlaceFor_staysOnChatCompletions_wholeAndStreamed(String field, String value) {
        ChatRequest request = chat("gpt-4.1", TOOL, "{\"role\":\"user\",\"content\":\"Hi\"}", ",\"" + field + "\":" + value);
        LlmProvider provider = openai();
        provider.chat(request);
        read(provider.streamChat(request.toBuilder().stream(true).build()));

        assertThat(sent).hasSize(2).allSatisfy(call -> {
            assertThat(call.url()).isEqualTo(OPENAI_CHAT);
            assertThat(call.body().path(field).toString()).isEqualTo(value);
            assertThat(call.body().at("/tools/0/function/name").asText()).isEqualTo("lookup");
            assertThat(call.body().at("/tools/0/function").has("strict")).isFalse();
            assertThat(call.body().has("reasoning_effort")).isFalse();
        });
    }

    /** A model that reasons by default refuses these too, and the caller reads why: nothing is dropped to move them. */
    @ParameterizedTest
    @CsvSource(delimiter = '|', value = {"stop | [\"END\"]", "seed | 7", "frequency_penalty | 0.5",
            "presence_penalty | 0.0", "max_tokens | 15"})
    void whatTheResponsesApiCannotTake_isNotMoved_andTheRefusalReachesTheCaller(String field, String value) {
        LlmProvider provider = openai();
        provider.chat(chat(""));
        sent.clear();

        for (boolean stream : new boolean[] {false, true}) {
            assertThatThrownBy(() -> call(provider, chat(",\"" + field + "\":" + value), stream))
                    .isInstanceOf(GatewayException.class).hasMessageContaining(DEFAULT_REASONING_REFUSAL);
        }
        assertThat(sent).extracting(Sent::url).containsExactly(OPENAI_CHAT, OPENAI_CHAT);
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void aTokenLimitAtTheResponsesMinimum_isMoved(boolean stream) {
        Sent call = moved(openai(), chat(",\"max_tokens\":16"), stream);

        assertThat(call.url()).isEqualTo(OPENAI_RESPONSES);
        assertThat(call.body().path("max_output_tokens").asInt()).isEqualTo(16);
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void noTools_orAnEffortOfNone_isChatCompletions(boolean stream) {
        ChatRequest tools = chat("").toBuilder().stream(stream).build();
        for (ChatRequest request : List.of(tools.toBuilder().tools(null).build(), tools.toBuilder().tools(List.of()).build(),
                tools.toBuilder().reasoningEffort("none").build())) {
            sent.clear();
            assertThat(send(openai(), request, stream).url()).isEqualTo(OPENAI_CHAT);
        }
        assertThat(sent.get(0).body().path("reasoning_effort").asText()).isEqualTo("none");
    }

    // A named effort is as it was --------------------------------------------------------------

    /** The whole body, as it was before requests with no effort were sent here. */
    @Test
    void aNamedEffortsBody_isUnchanged() {
        Sent call = send(openai(), chat("gpt-6-luna", TOOL + "," + PATCH, TOOL_TURN, """
                ,"reasoning_effort":"low","max_tokens":15,"user":"u-1","tool_choice":{"type":"allowed_tools",
                 "allowed_tools":{"mode":"auto","tools":[{"type":"function","function":{"name":"lookup"}}]}}"""), false);

        assertThat(call.url()).isEqualTo(OPENAI_RESPONSES);
        assertThat(call.body()).isEqualTo(json("""
                {"model":"gpt-6-luna","input":[{"role":"user","content":[{"type":"input_text","text":"Go"}]},
                   {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{\\"q\\":\\"a\\"}"},
                   {"type":"custom_tool_call","call_id":"call_2","name":"apply_patch","input":"*** Begin"},
                   {"type":"function_call_output","call_id":"call_1","output":"found"},
                   {"type":"function_call_output","call_id":"call_2","output":"patched"}],
                 "tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}},
                          {"type":"custom","name":"apply_patch"}],
                 "tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"function","function":{"name":"lookup"}}]}},
                 "reasoning":{"effort":"low"},"max_output_tokens":15,"safety_identifier":"u-1","store":false,"stream":false}"""));
    }

    @Test
    void aNamedEffortsAnswer_isUnchanged() {
        ChatRequest request = chat(",\"reasoning_effort\":\"low\"");
        LlmProvider provider = openai();
        String filtered = response("incomplete", message("Hi"), "\"incomplete_details\":{\"reason\":\"content_filter\"},");
        upstream = (body, stream) -> stream
                ? event("{\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"served-model-2026\"}}")
                        + event("{\"type\":\"response.incomplete\",\"response\":" + filtered + "}")
                : filtered;

        ChatResponse whole = provider.chat(request);
        List<SseChunk> chunks = read(provider.streamChat(request));

        assertThat(whole.getModel()).isEqualTo("gpt-6-luna");
        assertThat(whole.getChoices().get(0).getFinishReason()).isEqualTo("length");
        assertThat(chunks).extracting(SseChunk::getId).containsExactly(null, "resp_1");
        assertThat(chunks).extracting(SseChunk::getModel).containsOnly("gpt-6-luna");
        assertThat(chunks).extracting(SseChunk::getUpstreamModel).containsOnlyNulls();
        assertThat(chunks.get(1).getFinishReason()).isEqualTo("length");

        upstream = (body, stream) -> response("failed", "", "\"error\":{\"code\":\"server_error\",\"message\":\"x\"},");
        assertThat(provider.chat(request).getChoices().get(0).getFinishReason()).isEqualTo("stop");
    }

    @Test
    void aNamedEffortWithAFieldResponsesHasNoPlaceFor_isStillRefused() {
        LlmProvider provider = openai();
        assertThatThrownBy(() -> provider.chat(chat(",\"reasoning_effort\":\"low\",\"seed\":7")))
                .isInstanceOf(GatewayException.class).hasMessageContaining("seed");
        assertThat(sent).isEmpty();
    }

    // The answer -------------------------------------------------------------------------------

    @Test
    void aWholeAnswer_readsAsChatCompletions() {
        upstream = (body, stream) -> response("completed", call(1), "");
        ChatResponse answer = openai().chat(chat(""));

        assertThat(answer.getId()).isEqualTo("resp_1");
        assertThat(answer.getObject()).isEqualTo("chat.completion");
        assertThat(answer.getModel()).isEqualTo("served-model-2026");
        assertThat(answer.getChoices()).singleElement().satisfies(c -> {
            assertThat(c.getFinishReason()).isEqualTo("tool_calls");
            assertThat(c.getMessage().getToolCalls()).singleElement().satisfies(t -> {
                assertThat(t.getId()).isEqualTo("call_1");
                assertThat(t.getArguments()).isEqualTo("{\"q\":\"1\"}");
            });
        });
        usageIsWhole(answer.getUsage());
    }

    @Test
    void everyChunkOfAStream_carriesTheIdAndTheModel() {
        upstream = (body, stream) -> sse(call(1));
        List<SseChunk> chunks = read(openai().streamChat(chat("")));

        assertThat(chunks).extracting(SseChunk::getId).containsOnly("resp_1");
        assertThat(chunks).extracting(SseChunk::getModel).containsOnly("served-model-2026");
        assertThat(chunks).extracting(SseChunk::getUpstreamModel).containsOnly("served-model-2026");
        SseChunk last = chunks.get(chunks.size() - 1);
        assertThat(last.getFinishReason()).isEqualTo("tool_calls");
        usageIsWhole(last.getUsage());
    }

    private static void usageIsWhole(ChatResponse.Usage usage) {
        assertThat(usage.getPromptTokens()).isEqualTo(100);
        assertThat(usage.getCompletionTokens()).isEqualTo(20);
        assertThat(usage.getTotalTokens()).isEqualTo(120);
        assertThat(usage.getCachedInputTokens()).isEqualTo(60);
        assertThat(usage.getCacheWriteTokens()).isEqualTo(7);
        assertThat(usage.getReasoningTokens()).isEqualTo(9);
    }

    @ParameterizedTest
    @CsvSource({"content_filter,content_filter", "max_output_tokens,length"})
    void anIncompleteAnswer_finishesForItsReason(String reason, String finish) {
        String incomplete = response("incomplete", message("Hi"), "\"incomplete_details\":{\"reason\":\"" + reason + "\"},");
        upstream = (body, stream) -> stream
                ? event("{\"type\":\"response.incomplete\",\"response\":" + incomplete + "}") : incomplete;
        LlmProvider provider = openai();

        assertThat(provider.chat(chat("")).getChoices().get(0).getFinishReason()).isEqualTo(finish);
        assertThat(read(provider.streamChat(chat("")))).last()
                .satisfies(c -> assertThat(c.getFinishReason()).isEqualTo(finish));
    }

    /** The same failure is the same error, whether the answer is whole or streamed. */
    @ParameterizedTest
    @CsvSource({"server_error,PROVIDER_ERROR,502", "rate_limit_exceeded,PROVIDER_ERROR,429",
            "invalid_prompt,PROVIDER_REJECTED_REQUEST,400"})
    void aFailedResponse_isAnError(String code, String gatewayCode, int status) {
        String failed = response("failed", "", "\"error\":{\"code\":\"" + code + "\",\"message\":\"It broke\"},");
        upstream = (body, stream) -> stream
                ? event("{\"type\":\"response.failed\",\"response\":" + failed + "}") : failed;
        LlmProvider provider = openai();

        for (org.assertj.core.api.ThrowableAssert.ThrowingCallable call : List.<org.assertj.core.api.ThrowableAssert.ThrowingCallable>of(
                () -> provider.chat(chat("")), () -> read(provider.streamChat(chat(""))))) {
            assertThatThrownBy(call).isInstanceOfSatisfying(GatewayException.class, e -> {
                assertThat(e.getCode()).isEqualTo(gatewayCode);
                assertThat(e.getUpstreamStatus()).isEqualTo(status);
                assertThat(e).hasMessageContaining(code + ": It broke");
            });
        }
    }

    // Several tool rounds ----------------------------------------------------------------------

    /**
     * Three calls, each answered, then the text. The stub calls again until it has three results, and refuses a
     * result whose call is not in the conversation, as OpenAI does.
     */
    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void severalToolRounds_reachTheAnswer(boolean stream) {
        upstream = (body, streamed) -> {
            Set<String> calls = new HashSet<>();
            int results = 0;
            for (JsonNode item : body.path("input")) {
                if ("function_call".equals(item.path("type").asText())) calls.add(item.path("call_id").asText());
                if ("function_call_output".equals(item.path("type").asText())) {
                    assertThat(calls).contains(item.path("call_id").asText());
                    results++;
                }
            }
            String item = results < 3 ? call(results + 1) : message("Done");
            return streamed ? sse(item) : response("completed", item, "");
        };
        LlmProvider provider = openai();
        ChatRequest request = chat("gpt-6-luna", TOOL, "{\"role\":\"user\",\"content\":\"Go\"}", "");
        List<MultimodalMessage> conversation = new ArrayList<>(request.getMessages());
        List<String> finishes = new ArrayList<>();
        String answer = null;

        for (int round = 1; round <= 4; round++) {
            ChatRequest turn = request.toBuilder().messages(List.copyOf(conversation)).stream(stream).build();
            MultimodalMessage message = stream ? assembled(read(provider.streamChat(turn)), finishes)
                    : whole(provider.chat(turn), finishes);
            conversation.add(message);
            if (message.getToolCalls() == null) {
                answer = message.textContent();
                break;
            }
            for (ToolCall call : message.getToolCalls()) {
                assertThat(call.getArguments()).isEqualTo("{\"q\":\"" + round + "\"}");
                conversation.add(MultimodalMessage.toolResult(call.getId(), "result " + round));
            }
        }

        assertThat(answer).isEqualTo("Done");
        assertThat(finishes).containsExactly("tool_calls", "tool_calls", "tool_calls", "stop");
        assertThat(sent).extracting(Sent::url)
                .containsExactly(OPENAI_CHAT, OPENAI_RESPONSES, OPENAI_RESPONSES, OPENAI_RESPONSES, OPENAI_RESPONSES);
        assertThat(sent).allSatisfy(call -> {
            assertThat(call.body().has("reasoning")).isFalse();
            assertThat(call.body().path("model").asText()).isEqualTo("gpt-6-luna");
        });
        assertThat(sent.get(4).body().path("input")).hasSize(7);
        assertThat(sent.get(4).body().at("/input/6")).isEqualTo(json(
                "{\"type\":\"function_call_output\",\"call_id\":\"call_3\",\"output\":\"result 3\"}"));
    }

    private static MultimodalMessage whole(ChatResponse response, List<String> finishes) {
        finishes.add(response.getChoices().get(0).getFinishReason());
        return response.getChoices().get(0).getMessage();
    }

    /** A streamed turn put together as a client does. */
    private static MultimodalMessage assembled(List<SseChunk> chunks, List<String> finishes) {
        StringBuilder text = new StringBuilder();
        StringBuilder arguments = new StringBuilder();
        String id = null;
        String name = null;
        for (SseChunk chunk : chunks) {
            if (chunk.getDelta() != null) text.append(chunk.getDelta());
            for (ToolCallDelta d : chunk.getToolCalls() == null ? List.<ToolCallDelta>of() : chunk.getToolCalls()) {
                if (d.id() != null) id = d.id();
                if (d.name() != null) name = d.name();
                if (d.argumentsFragment() != null) arguments.append(d.argumentsFragment());
            }
        }
        finishes.add(chunks.get(chunks.size() - 1).getFinishReason());
        MultimodalMessage message = MultimodalMessage.assistant(text.toString());
        return id == null ? message
                : message.toBuilder().toolCalls(List.of(new ToolCall(id, name, arguments.toString()))).build();
    }
}
