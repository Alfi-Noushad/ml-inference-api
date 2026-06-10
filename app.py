import uvicorn
from fastapi import FastAPI
import torch
import torch.nn as nn
from pydantic import BaseModel


#it is class used to keep the model(linear)created in pytorch to convert the 3 input to 1 output
class ProductionNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(3, 1) # Expects 3 input numbers, outputs 1 number
    def forward(self, x):
        return self.layer(x)
    
#the instance of the model here
live_pytorch_model = ProductionNetwork()

#the trained model is saved to pth file here
torch.save( live_pytorch_model.state_dict(),"pytorch_checkpoint.pth")

live_pytorch_model.eval() #executes the model
#pydantic for the data validation that occurs through the api
class ModelInferenceRequest(BaseModel):
    x1: float
    x2: float
    x3: float

#creates the app FastApi
app = FastAPI(title="Enterprise Serialized Inference API",
              description="takes the input from the user...")
#it is used for the health check web api,(when the user enter the '/'[home page] it runs async..)
@app.get("/")
async def health_check():
    return {"status": "ONLINE"}

@app.post("/predict")
async def run_prediction(data : ModelInferenceRequest):
    inputs = [data.x1,data.x2,data.x3] #gets the value from the user and checks the datatype

    #converts the input to pytorch matrix(tensors)
    input_tensor = torch.tensor([inputs], dtype=torch.float32)
    
    with torch.no_grad():
        #predicts the value
        prediction_tensor = live_pytorch_model(input_tensor)
        final_score = prediction_tensor.item()

    return {
        "validation_check": "PASSED",
        "model_output_score": round(final_score, 4)
    }

#exutes the main
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

#input 1.2,2.2,3.2 taken from the user