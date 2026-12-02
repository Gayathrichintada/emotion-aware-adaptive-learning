from datasets import load_dataset

# Dataset 1: GoEmotions
go_emotions = load_dataset(
    "google-research-datasets/go_emotions"
)
go_emotions.save_to_disk("data/go_emotions")

# Dataset 2: DAIR.AI Emotion
dair_emotion = load_dataset("dair-ai/emotion")
dair_emotion.save_to_disk("data/dair_emotion")

print("Both datasets downloaded successfully!")
print(go_emotions)
print(dair_emotion)