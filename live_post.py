"""Send one POST request to the deployed API and print the result.

Usage (from the project root):

    python live_post.py [base-url]

The base URL defaults to the deployed Render app. Pass another URL, or set the
API_URL environment variable, to query a different deployment.
"""
import os
import sys

import requests

DEFAULT_URL = "https://census-income-api-8k0m.onrender.com"

SAMPLE = {
    "age": 52,
    "workclass": "Self-emp-inc",
    "fnlgt": 287927,
    "education": "Doctorate",
    "education-num": 16,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 50,
    "native-country": "United-States",
}


def main():
    """POST the sample record to <base url>/predict and print the response."""
    base_url = (sys.argv[1] if len(sys.argv) > 1
                else os.environ.get("API_URL", DEFAULT_URL)).rstrip("/")
    response = requests.post(f"{base_url}/predict", json=SAMPLE, timeout=60)
    print(f"POST {base_url}/predict")
    print(f"Status code: {response.status_code}")
    print(f"Inference result: {response.json()}")


if __name__ == "__main__":
    main()
