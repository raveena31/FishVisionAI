import torch
import timm
from PIL import Image
from torchvision import transforms


class SpeciesClassifier:

    def __init__(self, model_path="models/best_species.pth"):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.classes = [
            "Black Sea Sprat",
            "Gilt-Head Bream",
            "Hourse Mackerel",
            "Red Mullet",
            "Red Sea Bream",
            "Sea Bass",
            "Shrimp",
            "Striped Red Mullet",
            "Trout"
        ]

        self.model = timm.create_model(
            "efficientnet_b3",
            pretrained=False,
            num_classes=len(self.classes)
        )

        self.model.load_state_dict(
            torch.load(
                model_path,
                map_location=self.device
            )
        )

        self.model.to(self.device)

        self.model.eval()

        self.transform = transforms.Compose([

            transforms.Resize((300,300)),

            transforms.ToTensor(),

            transforms.Normalize(

                [0.485,0.456,0.406],

                [0.229,0.224,0.225]

            )

        ])

    #####################################################

    def predict(self, image_path):

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        image = image.unsqueeze(0).to(self.device)

        with torch.no_grad():

            output = self.model(image)

            probabilities = torch.softmax(output, dim=1)

            confidence, prediction = torch.max(
                probabilities,
                1
            )

        return {
    "class_id": prediction.item(),
    "species": self.classes[prediction.item()],
    "confidence": round(float(confidence) * 100, 2)
}