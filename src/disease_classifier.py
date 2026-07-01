import torch
import timm
from PIL import Image
from torchvision import transforms


class DiseaseClassifier:

    def __init__(self, model_path="models/best_disease.pth"):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.classes = [
            "Bacterial Red disease",
            "Bacterial diseases - Aeromoniasis",
            "Bacterial gill disease",
            "Fungal diseases Saprolegniasis",
            "Healthy Fish",
            "Parasitic diseases",
            "Viral diseases White tail disease"
        ]

        self.model = timm.create_model(
            "efficientnet_b0",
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

            transforms.Resize((224,224)),

            transforms.ToTensor(),

            transforms.Normalize(

                [0.485,0.456,0.406],

                [0.229,0.224,0.225]

            )

        ])

    ############################################################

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

            "disease": self.classes[prediction.item()],

            "confidence": round(
                float(confidence) * 100,
                2
            )

        }