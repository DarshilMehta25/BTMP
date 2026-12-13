class DemandPredictor:

    def __init__(self, service_classes, history_window):

        self.service_classes = service_classes
        self.history_window = history_window

        self.arrival_history = {}
        self.predicted_demand = {}

    def record_arrivals(self, class_id, arrivals):

        if class_id not in self.arrival_history:
            self.arrival_history[class_id] = []

        self.arrival_history[class_id].append(arrivals)

    def predict_class_demand(self, class_id):

        history = self.arrival_history.get(class_id, [])

        if len(history) == 0:
            return 0

        recent_history = history[-self.history_window:]

        prediction = sum(recent_history) / len(recent_history)

        self.predicted_demand[class_id] = prediction

        return prediction

    def predict_all_classes(self):

        for service_class in self.service_classes:

            self.predict_class_demand(service_class.service_class_id)

        return self.predicted_demand