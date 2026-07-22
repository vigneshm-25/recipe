import json

with open(r"marine surveillance\HRSID_JPG\annotations\train2017.json", "r") as f:
    data = json.load(f)

print(data.keys())
print(data["annotations"][0])