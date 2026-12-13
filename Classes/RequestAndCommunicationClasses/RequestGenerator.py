import random


class RequestGenerator:

    def __init__(self, service_classes, devices,
                 arrival_rates, accuracy_ranges,
                 deadline_ranges):

        self.service_classes = service_classes
        self.devices = devices

        self.arrival_rates = arrival_rates
        self.accuracy_ranges = accuracy_ranges
        self.deadline_ranges = deadline_ranges

        self.request_counter = 0

    def generate_requests(self, current_slot):

        requests = []

        for service_class in self.service_classes:

            arrival_rate = self.arrival_rates[
                service_class.class_id
            ]

            number_of_requests = random.poisson(arrival_rate)

            for _ in range(number_of_requests):

                request = self.generate_single_request(
                    service_class,
                    current_slot
                )

                requests.append(request)

        return requests

    def generate_single_request(self, service_class, current_slot):
        pass