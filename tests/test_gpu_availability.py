import modal

app = modal.App("payment-gate-test")

@app.function(gpu="T4")
def check():
    return "ok"

@app.local_entrypoint()
def main():
    print(check.remote())
