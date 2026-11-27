# Day 06 facilitator

## Dict solution check

Index users by id; accumulate sum/count per country; skip null amounts; RO may be absent from averages or present with null — they must say.

Complexity: O(U + T) with dict index.

## Design stop conditions

Stop if no label definition (e.g. chargeback within 7/30 days) or no monitoring (precision drift, volume, latency, feedback delay).
