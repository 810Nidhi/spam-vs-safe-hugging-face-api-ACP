import requests
import time
from config import HF_API_KEY

# Setup
MODEL = "facebook/bart-large-mnli"
API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL}"
HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"}
LABELS = ["Spam", "Safe"]


def classify_message(message):
    payload = {
        "inputs": message,
        "parameters": {"candidate_labels": LABELS}
    }

    for attempt in range(3):  # retry 3 times
        try:
            response = requests.post(
                API_URL,
                headers=HEADERS,
                json=payload,
                timeout=60
            )

            if not response.ok:
                raise RuntimeError(f"API error: {response.status_code} - {response.text}")

            data = response.json()

            # If response is a list → take first element
            if isinstance(data, list):
                data = data[0]

            # Handle "model loading" case
            if "error" in data:
                print("⏳ Model loading... retrying")
                time.sleep(5)
                continue

            # Case 1: single result
            if "label" in data and "score" in data:
                results = [(data["label"], data["score"])]

            # Case 2: multiple labels
            elif "labels" in data and "scores" in data:
                results = list(zip(data["labels"], data["scores"]))

            else:
                raise RuntimeError(f"Unexpected API response: {data}")

            return sorted(results, key=lambda x: x[1], reverse=True)

        except requests.exceptions.Timeout:
            print(f"⏳ Timeout... retrying ({attempt + 1}/3)")
            time.sleep(3)

        except requests.exceptions.RequestException as e:
            print(f"⚠️ Network error: {e}")
            time.sleep(3)

    raise RuntimeError("❌ Failed after multiple retries. Try again later.")


def show_results(message, results):
    label, score = results[0]

    print("\n" + "=" * 44)
    print("Spam vs Safe Message Classifier")
    print("=" * 44)
    print(f"Message: {message}")
    print(f"Result: {label} ({score*100:.1f}%)\n")

    for i, (lbl, scr) in enumerate(results, 1):
        print(f"{i}. {lbl}: {scr*100:.1f}%")

    if label == "Spam":
        print("\n⚠️  Don't click links or share info!")
    else:
        print("\n✅ Looks safe, still be cautious!")

    print("=" * 44)


def main():
    print("Spam Classifier - Type 'exit' to quit\n")

    while True:
        msg = input("Message: ").strip()

        if msg.lower() == "exit" or "q":
            print("Goodbye!")
            break

        if not msg:
            print("Enter a message!\n")
            continue

        try:
            results = classify_message(msg)
            show_results(msg, results)
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()