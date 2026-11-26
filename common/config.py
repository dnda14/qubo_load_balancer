import os


PORT_OFFSET = int(os.environ.get("LB_PORT_OFFSET", "20000"))
NODE_PROFILE = os.environ.get("LB_NODE_PROFILE", "current")
if NODE_PROFILE not in ("current", "thesis"):
    raise ValueError("LB_NODE_PROFILE must be current or thesis")
SPEED_B, SPEED_C = ((0.7, 0.45) if NODE_PROFILE == "thesis"
                    else (0.8, 0.65))

LOCAL_NODES = [
    {"id": "node-a", "url": f"http://127.0.0.1:{5001 + PORT_OFFSET}", "speed": 1.0},
    {"id": "node-b", "url": f"http://127.0.0.1:{5002 + PORT_OFFSET}", "speed": SPEED_B},
    {"id": "node-c", "url": f"http://127.0.0.1:{5003 + PORT_OFFSET}", "speed": SPEED_C},
    {"id": "node-d", "url": f"http://127.0.0.1:{6004 + PORT_OFFSET}", "speed": 0.5},
    {"id": "node-e", "url": f"http://127.0.0.1:{6005 + PORT_OFFSET}", "speed": 0.4},
]

NODE_SPEED = {n["id"]: n["speed"] for n in LOCAL_NODES}

# Pesos enteros proporcionales a la velocidad, para Weighted Round Robin
WRR_WEIGHTS = {"node-a": 100, "node-b": int(SPEED_B * 100),
               "node-c": int(SPEED_C * 100), "node-d": 50, "node-e": 40}
