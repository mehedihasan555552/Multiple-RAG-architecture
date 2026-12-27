# Fleet API Reference

## Authentication
Requests are authenticated with a bearer token in the Authorization header. Tokens are created in the developer console and expire after 60 minutes. Refresh tokens are valid for 30 days.

## Rate limits
Each API key may send 120 requests per minute. Requests above the limit receive status 429 and a Retry-After header with the number of seconds to wait.

## Pagination
List endpoints return 50 items per page. Pass the value of next_cursor as the cursor parameter to fetch the following page.

## Webhooks
Webhooks deliver pump alerts to your endpoint. A delivery that fails is retried five times with increasing delays. Verify the X-Fleet-Signature header before trusting a payload.

## Errors
Error responses contain a code, a message and a request identifier. Include the request identifier when you contact support.
