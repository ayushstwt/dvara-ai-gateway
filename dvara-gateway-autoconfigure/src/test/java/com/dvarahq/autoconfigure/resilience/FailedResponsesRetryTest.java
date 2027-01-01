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
package com.dvarahq.autoconfigure.resilience;

import com.dvarahq.core.exception.GatewayException;
import com.dvarahq.core.model.ChatRequest;
import com.dvarahq.core.model.MultimodalMessage;
import com.dvarahq.core.model.ToolDefinition;
import com.dvarahq.providers.openai.OpenAiProvider;
import io.github.resilience4j.circuitbreaker.CircuitBreaker;
import io.github.resilience4j.circuitbreaker.CircuitBreakerConfig;
import io.github.resilience4j.retry.Retry;
import io.github.resilience4j.retry.RetryConfig;
import io.github.resilience4j.timelimiter.TimeLimiter;
import io.github.resilience4j.timelimiter.TimeLimiterConfig;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.springframework.http.MediaType;
import org.springframework.test.web.client.ExpectedCount;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.RestClient;

import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.anything;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withBadRequest;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;

/**
 * OpenAI's Responses API can answer 200 with a response whose status is {@code failed}. For a chat request with tools
 * that a model refused on Chat Completions because it reasons by default, that is a failed call: retried, and counted against the provider, by the same rules as an
 * HTTP error.
 */
class FailedResponsesRetryTest {

    private static final String DONE = """
            {"id":"resp_2","status":"completed","model":"gpt-6-luna","output":[{"type":"message","role":"assistant",
             "content":[{"type":"output_text","text":"Hi"}]}]}""";

    /** Calls to the Responses API. */
    private final AtomicInteger calls = new AtomicInteger();
    private final CircuitBreaker breaker = CircuitBreaker.of("test", CircuitBreakerConfig.custom()
            .slidingWindowSize(100).minimumNumberOfCalls(100)
            .recordException(ResilienceAutoConfiguration::isProviderFailure).build());

    /** A provider whose first {@code failures} answers failed with {@code code}. */
    private ResilientLlmProvider provider(String code, int failures) {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer.bindTo(builder).build().expect(ExpectedCount.manyTimes(), anything())
                .andRespond(request -> (request.getURI().getPath().endsWith("/chat/completions") ? withBadRequest().body("""
                        {"error":{"message":"On this model, function tools conflict with the default 'reasoning_effort' in Chat Completions."}}""")
                        : withSuccess(calls.incrementAndGet() > failures ? DONE : """
                        {"id":"resp_1","status":"failed","output":[],"error":{"code":"%s","message":"It broke"}}"""
                        .formatted(code), MediaType.APPLICATION_JSON)).createResponse(request));
        // The production rule for what is worth retrying, so the test exercises the real decision.
        Retry retry = Retry.of("test", RetryConfig.custom().maxAttempts(3).waitDuration(Duration.ofMillis(5))
                .retryOnException(ResilienceAutoConfiguration::isRetryable).build());
        TimeLimiter limiter = TimeLimiter.of("test", TimeLimiterConfig.custom().timeoutDuration(Duration.ofSeconds(5)).build());
        return new ResilientLlmProvider(
                new OpenAiProvider(key -> Optional.of("test-key"), "https://api.openai.com/v1", builder),
                breaker, retry, limiter, limiter);
    }

    private static ChatRequest request() {
        return ChatRequest.builder().model("gpt-6-luna").messages(List.of(MultimodalMessage.user("Hi")))
                .tools(List.of(new ToolDefinition("lookup", null, Map.of("type", "object")))).build();
    }

    /** The refusal that moves the request is not a fault at the provider. */
    @Test
    void theRefusalThatMovesARequest_isNotCountedAgainstTheProvider() {
        provider("server_error", 0).chat(request());
        assertThat(calls).hasValue(1);
        assertThat(breaker.getMetrics().getNumberOfFailedCalls()).isZero();
        assertThat(breaker.getMetrics().getNumberOfSuccessfulCalls()).isOne();
    }

    @Test
    void aFaultAtTheProvider_isRetried_andTheNextAnswerIsReturned() {
        assertThat(provider("server_error", 1).chat(request()).getChoices().get(0).getMessage().textContent()).isEqualTo("Hi");
        assertThat(calls).hasValue(2);
    }

    /** A limit is retried but is not the provider being down; a rejected request is neither. */
    @ParameterizedTest
    @CsvSource({"server_error,3,3,PROVIDER_ERROR", "rate_limit_exceeded,3,0,PROVIDER_ERROR",
            "invalid_prompt,1,0,PROVIDER_REJECTED_REQUEST"})
    void whatIsRetriedAndCounted_dependsOnTheCode(String code, int attempts, int counted, String gatewayCode) {
        ResilientLlmProvider provider = provider(code, 100);

        assertThatThrownBy(() -> provider.chat(request())).isInstanceOfSatisfying(GatewayException.class,
                e -> assertThat(e.getCode()).isEqualTo(gatewayCode));
        assertThat(calls).hasValue(attempts);
        assertThat(breaker.getMetrics().getNumberOfFailedCalls() > 0).isEqualTo(counted > 0);
    }
}
