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
package com.dvarahq.core.model;

import com.dvarahq.core.util.JsonMapper;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;

/** A cache may keep a response as JSON, so a thinking block must read back as it was written. */
class ThinkingBlockJsonTest {

    @Test
    void whoWroteTheThinkingSurvivesJson() throws Exception {
        for (ContentBlock block : new ContentBlock[] {ContentBlock.ThinkingBlock.ofCompatibleHost("hm"),
                new ContentBlock.ThinkingBlock("hm", "sig"), new ContentBlock.ThinkingBlock("hm", null)}) {
            String json = JsonMapper.instance().writeValueAsString(block);

            assertThat(JsonMapper.instance().readValue(json, ContentBlock.class)).as(json).isEqualTo(block);
        }
    }

    /** Entries stored before the flag existed have no such field, and new ones for Claude look the same. */
    @Test
    void theFlagIsWrittenOnlyWhenTrue() throws Exception {
        String json = "{\"type\":\"thinking\",\"thinking\":\"hm\",\"signature\":\"sig\"}";

        assertThat(JsonMapper.instance().writeValueAsString(new ContentBlock.ThinkingBlock("hm", "sig")))
                .isEqualTo(json);
        assertThat(JsonMapper.instance().readValue(json, ContentBlock.class))
                .isEqualTo(new ContentBlock.ThinkingBlock("hm", "sig"));
    }
}
