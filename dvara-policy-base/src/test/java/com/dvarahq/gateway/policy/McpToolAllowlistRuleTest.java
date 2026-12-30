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
package com.dvarahq.gateway.policy;

import com.dvarahq.core.model.ChatRequest;
import com.dvarahq.core.policy.PolicyContext;
import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.Set;

import static org.assertj.core.api.Assertions.assertThat;

class McpToolAllowlistRuleTest {

    private final ChatRequest request = ChatRequest.builder().model("m").build();

    @Test
    void matches_toolNotInAllowlist_returnsTrue() {
        var rule = new McpToolAllowlistRule(Set.of("read_file", "search"));
        assertThat(rule.matches(context(Map.of("mcp.tool_name", "delete_file")), request)).isTrue();
    }

    @Test
    void doesNotMatch_toolInAllowlist_returnsFalse() {
        var rule = new McpToolAllowlistRule(Set.of("read_file", "search"));
        assertThat(rule.matches(context(Map.of("mcp.tool_name", "read_file")), request)).isFalse();
    }

    @Test
    void nullAttributes_returnsFalse() {
        var rule = new McpToolAllowlistRule(Set.of("read_file"));
        assertThat(rule.matches(context(null), request)).isFalse();
    }

    @Test
    void missingToolName_returnsFalse() {
        var rule = new McpToolAllowlistRule(Set.of("read_file"));
        assertThat(rule.matches(context(Map.of("mcp.server_id", "delete_file")), request)).isFalse();
    }

    @Test
    void nonStringToolName_isComparedAsString_returnsFalse() {
        var rule = new McpToolAllowlistRule(Set.of("7"));
        assertThat(rule.matches(context(Map.of("mcp.tool_name", 7)), request)).isFalse();
    }

    private static PolicyContext context(Map<String, Object> attributes) {
        return new PolicyContext("w", null, null, attributes);
    }
}
