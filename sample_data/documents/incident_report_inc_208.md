# Incident Report INC-208

## Summary
On 14 March 2025 customers could not pay in the web shop for 52 minutes.

## Root cause
The payment outage on 14 March was caused by change CHG-4471, which reduced the connection pool of the ledger database from 200 to 20.

## Impact
About 3,400 payments failed. No money was lost and no personal data was exposed.

## Follow-up
Changes to database limits now need a load test before they are released.
