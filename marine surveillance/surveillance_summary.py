class SurveillanceSummary:

    def __init__(self, report):
        """
        report = analytics.report()
        """
        self.report = report

    def generate(self):

        traffic = self.report["traffic"]

        occupancy = self.report["occupancy"]["occupancy_percent"]

        score = self.report["score"]["score"]

        status = self.report["score"]["status"]

        hotspots = len(self.report["hotspots"])

        density = self.report["density"]

        ship_count = int(density.sum())

        # -----------------------------------------
        # Risk Level
        # -----------------------------------------

        if traffic == "HIGH" or occupancy >= 70 or hotspots >= 4:
            risk = "HIGH"

        elif traffic == "MEDIUM" or occupancy >= 40 or hotspots >= 2:
            risk = "MEDIUM"

        else:
            risk = "LOW"

        # -----------------------------------------
        # Vessel Distribution
        # -----------------------------------------

        if hotspots == 0:
            distribution = "Ships are evenly distributed across the monitored region."

        elif hotspots == 1:
            distribution = "A localized concentration of vessels has been identified."

        else:
            distribution = "Multiple congestion zones have been detected."

        # -----------------------------------------
        # Congestion Assessment
        # -----------------------------------------

        if occupancy < 25:
            congestion = "No significant congestion detected."

        elif occupancy < 60:
            congestion = "Moderate port utilization observed."

        else:
            congestion = "Heavy congestion detected."

        # -----------------------------------------
        # Recommendation
        # -----------------------------------------

        if risk == "LOW":

            recommendation = (
                "Continue routine monitoring. "
                "Current maritime activity appears normal."
            )

        elif risk == "MEDIUM":

            recommendation = (
                "Increase monitoring frequency and observe hotspot regions."
            )

        else:

            recommendation = (
                "Immediate attention recommended. "
                "Monitor vessel movement and port operations closely."
            )

        # -----------------------------------------
        # Summary
        # -----------------------------------------

        summary = f"""

============================================================
              AI SURVEILLANCE SUMMARY
============================================================

Current Port Status : {status}

Risk Level          : {risk}

Situation Assessment
------------------------------------------------------------

• Total vessels detected : {ship_count}

• Traffic level is {traffic}.

• Port occupancy is {occupancy:.2f}%.

• Occupancy score is {score:.2f}.

• Hotspots detected : {hotspots}

• {distribution}

• {congestion}

Recommendation
------------------------------------------------------------

{recommendation}

============================================================
"""

        return summary