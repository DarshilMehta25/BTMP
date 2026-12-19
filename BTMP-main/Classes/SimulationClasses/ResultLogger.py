import csv


class ResultLogger:

    def __init__(self, filename):

        self.filename = filename

        self.results = []

    def add_result(self, algorithm, slot, metrics):

        self.results.append({
            "algorithm": algorithm,
            "slot": slot,
            "metrics": metrics
        })

    def save_results(self):

        with open(self.filename, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "Algorithm",
                "Slot",
                "Profit",
                "Completion Ratio",
                "Compute Utilization",
                "Bandwidth Utilization"
            ])

            for result in self.results:

                writer.writerow([
                    result["algorithm"],
                    result["slot"],
                    result["metrics"].get("profit", 0),
                    result["metrics"].get("completion_ratio", 0),
                    result["metrics"].get("compute_utilization", 0),
                    result["metrics"].get("bandwidth_utilization", 0)
                ])