from src.detector import FishDetector
from src.species_classifier import SpeciesClassifier
from src.disease_classifier import DiseaseClassifier
from src.biomass import BiomassEstimator


class FishVisionPipeline:

    def __init__(self):

        print("Loading models...")

        self.detector = FishDetector(
            model_path="models/best.pt",
            output_dir="outputs"
        )

        self.species = SpeciesClassifier(
            model_path="models/best_species.pth"
        )

        self.disease = DiseaseClassifier(
            model_path="models/best_disease.pth"
        )

        self.biomass = BiomassEstimator()

        print("All models loaded successfully!")

    #####################################################################

    def run(self, image_path):

        detections = self.detector.detect(image_path)

        results = []

        for fish in detections:

            crop = fish["crop_path"]

            # Species Prediction
            species = self.species.predict(crop)

            # Disease Prediction
            disease = self.disease.predict(crop)

            # Biomass Estimation
            biomass = self.biomass.estimate(
                species["species"],
                fish["bbox"]
            )

            fish_result = {

                "id": fish["id"],

                "bbox": fish["bbox"],

                "crop_path": crop,

                "detection_confidence": round(
                    fish["confidence"] * 100,
                    2
                ),

                "species": species["species"],

                "species_confidence": species["confidence"],

                "disease": disease["disease"],

                "disease_confidence": disease["confidence"],

                "length_cm": biomass["length_cm"],

                "weight_g": biomass["weight_g"]

            }

            results.append(fish_result)

        return results