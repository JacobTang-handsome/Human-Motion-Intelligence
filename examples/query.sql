-- Run in a directory containing datasets/demo-swing after demo --parquet.
SELECT stream_id, count(*) AS row_count,
       min(timestamp_ns) AS first_ns, max(timestamp_ns) AS last_ns
FROM read_parquet('datasets/demo-swing/events/*/samples.parquet')
GROUP BY stream_id
ORDER BY stream_id;
