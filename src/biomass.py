class BiomassEstimator:

    def __init__(self):

        # Species-specific coefficients
        # Weight = a × Length^b

        self.coefficients = {

            "Black Sea Sprat": (0.0065, 3.08),

            "Gilt-Head Bream": (0.0120, 3.05),

            "Hourse Mackerel": (0.0082, 3.11),

            "Red Mullet": (0.0091, 3.04),

            "Red Sea Bream": (0.0115, 3.07),

            "Sea Bass": (0.0135, 3.12),

            "Shrimp": (0.0045, 2.90),

            "Striped Red Mullet": (0.0102, 3.06),

            "Trout": (0.0145, 3.09)

        }

        # Approximate conversion from pixels to cm
        # Adjust later using calibration if needed
        self.pixel_to_cm = 0.08

    ########################################################

    def estimate(self, species, bbox):

        x1, y1, x2, y2 = bbox

        width = x2 - x1
        height = y2 - y1

        # Use the larger dimension as fish length
        pixel_length = max(width, height)

        length_cm = pixel_length * self.pixel_to_cm

        a, b = self.coefficients.get(
            species,
            (0.01, 3)
        )

        weight = a * (length_cm ** b)

        return {

            "length_cm": round(length_cm, 2),

            "weight_g": round(weight, 2)

        }