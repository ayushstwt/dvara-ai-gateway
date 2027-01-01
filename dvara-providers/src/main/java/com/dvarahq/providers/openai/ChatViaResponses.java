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
package com.dvarahq.providers.openai;

import com.dvarahq.core.exception.GatewayException;
import com.dvarahq.core.model.ChatRequest;
import com.dvarahq.core.model.ContentBlock;
import com.dvarahq.core.model.MultimodalMessage;
import com.dvarahq.core.model.OpenAiResponsesBody;
import com.dvarahq.core.model.ResponseFormat;
import com.dvarahq.core.model.ToolCall;
import com.dvarahq.core.model.ToolDefinition;
import com.dvarahq.core.util.JsonMapper;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;

/**
 * A chat request sent to OpenAI's Responses API instead of Chat Completions.
 *
 * <p>OpenAI's Chat Completions refuses function tools together with a reasoning effort on its newest models
 * ("use /v1/responses or set reasoning_effort to 'none'"). A chat request with both, on a route to a provider that
 * has the Responses API, is written as a Responses API body here and sent there; the answer comes back as the
 * gateway's own response, which the chat doorway renders in the Chat Completions shape, whole or streamed.</p>
 *
 * <p>It also refuses tools with no effort named, on a model that reasons by default. The gateway does not know which
 * models those are, so such a request goes to Chat Completions first and comes here only when it is refused for that
 * ({@link #refusedForDefaultReasoning}).</p>
 *
 * <p>With an effort named, fields the Responses API has no place for ({@code stop}, {@code seed}, the penalties) are
 * refused rather than dropped. With none named, a request with one of them, or with a token limit under the Responses
 * API's minimum, is not moved, and OpenAI's refusal reaches the client.</p>
 *
 * <p>With no effort named, the body has no {@code reasoning}, so the model uses its own default, and what the two
 * APIs read differently is written so that the request means what it means on Chat Completions: see
 * {@link #effortUnnamed}. A message's {@code name} is not sent: no Responses API message has one. Encrypted reasoning
 * is not asked for: the chat shape has no way to hand it back to the client, so each chat turn starts without the
 * previous turn's reasoning.</p>
 */
final class ChatViaResponses {

    private ChatViaResponses() {
    }

    /** The smallest {@code max_output_tokens} the Responses API takes; Chat Completions has no such minimum. */
    static final int MIN_OUTPUT_TOKENS = 16;

    /** Whether this chat request goes to the Responses API: it has tools and asks for a reasoning effort. */
    static boolean needed(ChatRequest request) {
        return hasTools(request) && !effortUnnamed(request) && !"none".equals(request.getReasoningEffort());
    }

    /**
     * Whether this chat request may go to the Responses API once Chat Completions has refused it: it has tools, names
     * no reasoning effort, and has nothing the Responses API cannot take.
     */
    static boolean canMove(ChatRequest request) {
        return hasTools(request) && effortUnnamed(request) && withoutAPlace(request).isEmpty()
                && (request.getMaxTokens() == null || request.getMaxTokens() >= MIN_OUTPUT_TOKENS);
    }

    private static boolean hasTools(ChatRequest request) {
        return request.getOpenAiResponses() == null && request.getTools() != null && !request.getTools().isEmpty();
    }

    /**
     * Whether Chat Completions refused a request with tools and no effort because the model reasons by default: "On
     * this model, function tools conflict with the default 'reasoning_effort' in Chat Completions." OpenAI gives it
     * no code of its own, so it is known by its words: a 400 that names both the tools and {@code reasoning_effort},
     * which the request did not send. Should OpenAI word it otherwise, the refusal reaches the client.
     */
    static boolean refusedForDefaultReasoning(GatewayException refusal) {
        if (!Integer.valueOf(400).equals(refusal.getUpstreamStatus()) || refusal.getMessage() == null) return false;
        String said = refusal.getMessage().toLowerCase(java.util.Locale.ROOT);
        return said.contains("tools") && said.contains("reasoning_effort");
    }

    /**
     * Whether the request names no reasoning effort. Such a request was written for Chat Completions' defaults, so it
     * must mean the same on the Responses API: a function's {@code strict} left out is sent as false, because the
     * Responses API would otherwise try strict mode; a custom tool's result is sent as one; and an
     * {@code allowed_tools} choice takes the Responses API's shape.
     */
    static boolean effortUnnamed(ChatRequest request) {
        return request.getReasoningEffort() == null;
    }

    /** The request as a Responses API body, kept for the provider to send as the gateway's own. */
    static OpenAiResponsesBody body(ChatRequest request) {
        refuseWhatHasNoPlace(request);
        boolean effortUnnamed = effortUnnamed(request);
        ObjectNode body = JsonMapper.instance().createObjectNode();
        body.put("model", request.getModel());
        Set<String> custom = request.getTools().stream().filter(ToolDefinition::isCustom)
                .map(ToolDefinition::getName).collect(Collectors.toSet());
        Set<String> customCalls = effortUnnamed ? customCallIds(request.getMessages(), custom) : Set.of();
        ArrayNode input = body.putArray("input");
        for (MultimodalMessage m : request.getMessages()) {
            items(m, custom, customCalls, input);
        }
        ArrayNode tools = body.putArray("tools");
        for (ToolDefinition t : request.getTools()) {
            ObjectNode tool = tool(t);
            if (effortUnnamed && !t.isCustom() && t.getStrict() == null) {
                tool.put("strict", false);
            }
            tools.add(tool);
        }
        if (request.getToolChoice() != null) {
            JsonNode allowed = effortUnnamed ? allowedTools(request.getToolChoice()) : null;
            body.set("tool_choice", allowed != null ? allowed : toolChoice(request.getToolChoice()));
        }
        if (!effortUnnamed) body.putObject("reasoning").put("effort", request.getReasoningEffort());
        if (request.getMaxTokens() != null) body.put("max_output_tokens", request.getMaxTokens());
        if (request.getTemperature() != null) body.put("temperature", request.getTemperature());
        if (request.getTopP() != null) body.put("top_p", request.getTopP());
        if (request.getParallelToolCalls() != null) body.put("parallel_tool_calls", request.getParallelToolCalls());
        if (request.getPromptCacheKey() != null) body.put("prompt_cache_key", request.getPromptCacheKey());
        if (request.getUser() != null) body.put("safety_identifier", request.getUser());
        ObjectNode text = textControls(request);
        if (text != null) body.set("text", text);
        body.put("store", false);
        return new OpenAiResponsesBody(body, request.getMessages(), List.of());
    }

    /** The fields this request sets that the Responses API has no place for. */
    private static List<String> withoutAPlace(ChatRequest request) {
        List<String> fields = new ArrayList<>();
        if (request.getStop() != null && !request.getStop().isEmpty()) fields.add("stop");
        if (request.getSeed() != null) fields.add("seed");
        if (request.getFrequencyPenalty() != null) fields.add("frequency_penalty");
        if (request.getPresencePenalty() != null) fields.add("presence_penalty");
        return fields;
    }

    private static void refuseWhatHasNoPlace(ChatRequest request) {
        List<String> fields = withoutAPlace(request);
        if (!fields.isEmpty()) {
            throw new GatewayException("UNSUPPORTED_CAPABILITY", "With tools and a reasoning effort this request "
                    + "goes to OpenAI's Responses API, which has no " + String.join(", ", fields)
                    + "; send the request without " + (fields.size() == 1 ? "it." : "them."));
        }
    }

    /** The ids of the calls to custom tools in the conversation. */
    private static Set<String> customCallIds(List<MultimodalMessage> messages, Set<String> custom) {
        return messages.stream().filter(m -> m.getToolCalls() != null).flatMap(m -> m.getToolCalls().stream())
                .filter(call -> call.getId() != null && custom.contains(call.getName()))
                .map(ToolCall::getId).collect(Collectors.toSet());
    }

    /**
     * One chat message as the Responses API's input items. A result of a call in {@code customCalls} is a custom
     * tool's.
     */
    private static void items(MultimodalMessage m, Set<String> custom, Set<String> customCalls, ArrayNode input) {
        String role = m.getRole();
        List<ContentBlock> content = m.getContent() == null ? List.of() : m.getContent();
        if ("tool".equals(role)) {
            ObjectNode out = input.addObject();
            out.put("type", m.getToolCallId() != null && customCalls.contains(m.getToolCallId())
                    ? "custom_tool_call_output" : "function_call_output");
            out.put("call_id", m.getToolCallId());
            boolean images = content.stream().anyMatch(b -> b instanceof ContentBlock.ImageBlock);
            if (images) {
                parts(content, out.putArray("output"), "input_text");
            } else {
                out.put("output", text(content));
            }
            return;
        }
        boolean assistant = "assistant".equals(role);
        if (!content.isEmpty() && content.stream().anyMatch(b -> !(b instanceof ContentBlock.TextBlock t) || !t.text().isEmpty())) {
            ObjectNode message = input.addObject();
            message.put("role", role);
            parts(content, message.putArray("content"), assistant ? "output_text" : "input_text");
        }
        if (m.getToolCalls() != null) {
            for (ToolCall call : m.getToolCalls()) {
                ObjectNode item = input.addObject();
                if (custom.contains(call.getName())) {
                    item.put("type", "custom_tool_call");
                    item.put("call_id", call.getId());
                    item.put("name", call.getName());
                    item.put("input", ToolDefinition.customInput(call.getArguments()));
                } else {
                    item.put("type", "function_call");
                    item.put("call_id", call.getId());
                    item.put("name", call.getName());
                    item.put("arguments", call.getArguments() == null ? "" : call.getArguments());
                }
            }
        }
    }

    private static void parts(List<ContentBlock> content, ArrayNode parts, String textType) {
        for (ContentBlock b : content) {
            if (b instanceof ContentBlock.TextBlock t) {
                parts.addObject().put("type", textType).put("text", t.text());
            } else if (b instanceof ContentBlock.ImageBlock image) {
                ObjectNode part = parts.addObject().put("type", "input_image")
                        .put("image_url", image.isUrl() ? image.data() : "data:" + image.mediaType() + ";base64," + image.data());
                if (image.detail() != null) part.put("detail", image.detail());
            }
            // Thinking blocks are Anthropic's own; a request carrying them is served by Anthropic only.
        }
    }

    private static String text(List<ContentBlock> content) {
        return content.stream().filter(b -> b instanceof ContentBlock.TextBlock)
                .map(b -> ((ContentBlock.TextBlock) b).text()).collect(Collectors.joining("\n"));
    }

    private static ObjectNode tool(ToolDefinition t) {
        ObjectNode out = JsonMapper.instance().createObjectNode();
        out.put("type", t.isCustom() ? "custom" : "function");
        out.put("name", t.getName());
        if (t.getDescription() != null) out.put("description", t.getDescription());
        if (t.isCustom()) {
            if (t.getFormat() != null) out.set("format", JsonMapper.instance().valueToTree(t.getFormat()));
        } else {
            if (t.getParameters() != null) out.set("parameters", JsonMapper.instance().valueToTree(t.getParameters()));
            if (t.getStrict() != null) out.put("strict", t.getStrict());
        }
        return out;
    }

    /** {@code tool_choice} in the Responses shape: a named choice is flat, {@code {type, name}}. */
    private static JsonNode toolChoice(Object choice) {
        if (choice instanceof Map<?, ?> m && m.get("type") != null) {
            String type = m.get("type").toString();
            if (m.get(type) instanceof Map<?, ?> named && named.get("name") != null) {
                return JsonMapper.instance().createObjectNode().put("type", type).put("name", named.get("name").toString());
            }
        }
        return JsonMapper.instance().valueToTree(choice);
    }

    /**
     * An {@code allowed_tools} choice in the Responses shape, or null for any other choice. Chat Completions nests
     * the mode and the tools under {@code allowed_tools}, and each tool's name under its type; here both are flat.
     */
    private static JsonNode allowedTools(Object choice) {
        if (!(choice instanceof Map<?, ?> m) || !"allowed_tools".equals(m.get("type"))
                || !(m.get("allowed_tools") instanceof Map<?, ?> allowed)) {
            return null;
        }
        ObjectNode out = JsonMapper.instance().createObjectNode().put("type", "allowed_tools");
        if (allowed.get("mode") != null) out.put("mode", allowed.get("mode").toString());
        if (allowed.get("tools") instanceof List<?> tools) {
            ArrayNode flat = out.putArray("tools");
            tools.forEach(t -> flat.add(toolChoice(t)));
        }
        return out;
    }

    private static ObjectNode textControls(ChatRequest request) {
        ObjectNode text = JsonMapper.instance().createObjectNode();
        if (request.getVerbosity() != null) text.put("verbosity", request.getVerbosity());
        ResponseFormat format = request.getResponseFormat();
        if (format instanceof ResponseFormat.JsonObject) {
            text.putObject("format").put("type", "json_object");
        } else if (format instanceof ResponseFormat.JsonSchema js) {
            ObjectNode f = text.putObject("format").put("type", "json_schema").put("name", js.name()).put("strict", js.strict());
            f.set("schema", JsonMapper.instance().valueToTree(js.schema()));
        }
        return text.isEmpty() ? null : text;
    }
}
