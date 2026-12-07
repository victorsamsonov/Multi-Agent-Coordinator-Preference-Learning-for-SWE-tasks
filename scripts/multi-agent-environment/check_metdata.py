# import json

# with open("traces/sqlfluff__sqlfluff-1733.json") as file:
#     trace = json.load(file)

# for event in trace["coordinator"]["events"]:
#     if event.get("kind") == "ActionEvent":
#         if event.get("tool_name") == "task":
#             print(event["action"]["prompt"])
#             print()