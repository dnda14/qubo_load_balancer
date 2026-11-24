import os


PORT_OFFSET = int(os.environ.get("LB_PORT_OFFSET", "20000"))

LOCAL_NODES = [
    {"id": "node-a", "url": f"http://127.0.0.1:{5001 + PORT_OFFSET}", "speed": 1.0},
    {"id": "node-b", "url": f"http://127.0.0.1:{5002 + PORT_OFFSET}", "speed": 0.8},
    {"id": "node-c", "url": f"http://127.0.0.1:{5003 + PORT_OFFSET}", "speed": 0.65},
    {"id": "node-d", "url": f"http://127.0.0.1:{6004 + PORT_OFFSET}", "speed": 0.5},
    {"id": "node-e", "url": f"http://127.0.0.1:{6005 + PORT_OFFSET}", "speed": 0.4},
]

NODE_SPEED = {n["id"]: n["speed"] for n in LOCAL_NODES}

# Pesos enteros proporcionales a la velocidad, para Weighted Round Robin
WRR_WEIGHTS = {"node-a": 100, "node-b": 80, "node-c": 65, "node-d": 50, "node-e": 40}
