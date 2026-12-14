# API limits and retries

The Free plan allows 60 API requests per minute. The Pro plan allows 600 requests per minute. The Enterprise default is 3,000 requests per minute, and an approved contract can raise that limit.

When the rate limit is exceeded, the API returns HTTP 429 and a Retry-After header measured in seconds. Clients should wait for that interval and use exponential backoff with jitter for repeated failures. Do not retry a non-idempotent write unless it has an idempotency key.

The bulk import endpoint accepts at most 100 records and 5 MB per request. Larger imports should be split into batches. A malformed record causes only that record to fail; the response identifies failed record IDs.
