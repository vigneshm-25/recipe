import numpy as np


class PortAnalytics:
    def __init__(self, dataframe, image_shape):
        """
        dataframe : pandas DataFrame containing ship detections
        image_shape : image.shape from OpenCV
        """

        self.df = dataframe
        self.height = image_shape[0]
        self.width = image_shape[1]
        self.image_area = self.height * self.width

    # -------------------------------------------------
    # Basic Statistics
    # -------------------------------------------------

    def ship_statistics(self):

        ship_count = len(self.df)

        small = (self.df["Size"] == "Small").sum()
        medium = (self.df["Size"] == "Medium").sum()
        large = (self.df["Size"] == "Large").sum()

        avg_conf = self.df["Confidence"].mean() * 100 if ship_count else 0

        return {
            "ship_count": ship_count,
            "small": small,
            "medium": medium,
            "large": large,
            "avg_confidence": avg_conf
        }

    # -------------------------------------------------
    # Traffic Classification
    # -------------------------------------------------

    def traffic_level(self):

        ships = len(self.df)

        if ships <= 10:
            return "LOW"

        elif ships <= 30:
            return "MEDIUM"

        return "HIGH"

    # -------------------------------------------------
    # Occupied Area
    # -------------------------------------------------

    def occupied_area(self):

        occupied_pixels = self.df["Area"].sum()

        occupancy_percent = (
            occupied_pixels /
            self.image_area
        ) * 100

        return {
            "occupied_pixels": occupied_pixels,
            "occupancy_percent": occupancy_percent
        }

    # -------------------------------------------------
    # Occupancy Score (0-100)
    # -------------------------------------------------

    def occupancy_score(self):

        ships = len(self.df)

        occupied = self.occupied_area()["occupancy_percent"]

        large = (self.df["Size"] == "Large").sum()

        count_score = min(ships / 30, 1.0) * 40

        area_score = min(occupied / 5, 1.0) * 40

        if ships == 0:
            large_score = 0
        else:
            large_score = (large / ships) * 20

        score = count_score + area_score + large_score

        score = min(score, 100)

        # Port Status (based on actual occupancy and ship count)

        if ships == 0:
            status = "EMPTY"

        elif occupied < 5:
            status = "LIGHTLY OCCUPIED"

        elif occupied < 20:
            status = "MODERATELY OCCUPIED"

        elif occupied < 40:
            status = "BUSY"

        else:
            status = "CONGESTED"

        return {
            "score": round(score, 2),
            "status": status
        }

    # -------------------------------------------------
    # Ship Density
    # -------------------------------------------------

    def density_map(self, rows=4, cols=4):

        density = np.zeros((rows, cols), dtype=int)

        cell_h = self.height / rows
        cell_w = self.width / cols

        for _, row in self.df.iterrows():

            x = row["Center_X"]
            y = row["Center_Y"]

            c = min(int(x / cell_w), cols - 1)
            r = min(int(y / cell_h), rows - 1)

            density[r, c] += 1

        return density

    # -------------------------------------------------
    # Hotspots
    # -------------------------------------------------

    def hotspots(self, threshold=3):

        density = self.density_map()

        hotspots = []

        rows, cols = density.shape

        for r in range(rows):
            for c in range(cols):

                if density[r, c] >= threshold:

                    hotspots.append({

                        "row": r,

                        "col": c,

                        "ships": int(density[r, c])
                    })

        return hotspots

    # -------------------------------------------------
    # Complete Report
    # -------------------------------------------------

    def report(self):

        return {

            "statistics": self.ship_statistics(),

            "traffic": self.traffic_level(),

            "occupancy": self.occupied_area(),

            "score": self.occupancy_score(),

            "density": self.density_map(),

            "hotspots": self.hotspots()
        }