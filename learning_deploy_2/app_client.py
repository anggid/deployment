import requests

url = "http://127.0.0.1:5002/predict"
data = {
    "historical_sales_values": [100, 120, 110, 130, 125, 140, 150, 145, 155, 160, 165, 170, 180]
}

response = requests.post(url, json=data)
print(response.status_code)
print(response.json())