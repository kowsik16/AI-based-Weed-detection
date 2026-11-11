import os
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS

url = os.environ["INFLUXDB_URL"]
token = os.environ["INFLUXDB_TOKEN"]
org = os.environ["INFLUXDB_ORG"]
bucket = os.environ["INFLUXDB_BUCKET"]

client = InfluxDBClient(url=url, token=token, org=org)

write_api = client.write_api(write_options=SYNCHRONOUS)

point = (
    Point("srd_metrics")
    .tag("source", "laptop")
    .field("fps", 25.5)
    .field("latency_ms", 38.2)
    .field("crop_count", 3)
    .field("weed_count", 2)
    .field("total_detections", 5)
    .field("avg_confidence", 0.87)
)

write_api.write(bucket=bucket, org=org, record=point)

print("SUCCESS: Test metrics sent to InfluxDB!")

client.close()