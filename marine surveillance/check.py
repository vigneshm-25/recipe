import json

with open(r"marine surveillance\HRSID_JPG\annotations\test2017.json", "r") as f:
    data = json.load(f)

print(data["annotations"][0])