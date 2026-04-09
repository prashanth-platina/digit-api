from fastapi import FastAPI,Body
from model import NeuralNetwork

app = FastAPI()
model = NeuralNetwork()

@app.post("/predict")
def predict(input: list[float]  = Body(...)):
    result = model.predict(input)
    return {"prediction":result}