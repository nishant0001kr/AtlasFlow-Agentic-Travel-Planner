import uvicorn

from atlasflow.api import app


if __name__ == "__main__":
    uvicorn.run("atlasflow.api:app", host="127.0.0.1", port=8000, reload=True)
