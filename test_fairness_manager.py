
from Classes.InfraAndDNNModelClass.ServiceClass import ServiceClass
from Classes.FairnessClasses.FairnessManager import FairnessManager

def test_fairness_manager():

    sc1 = ServiceClass("SC1", "Image Classification", 0.8, 0.7, 1)
    sc2 = ServiceClass("SC2", "Object Detection", 0.9, 0.8, 2)

    fairness = FairnessManager([sc1, sc2])

    # SC1: 10 arrivals, 5 completions.
    z1 = fairness.update_queue("SC1", 10, 5)

    assert abs(z1 - 2.0) < 1e-9

    # SC1: another 5 arrivals, 7 completions.
    z1 = fairness.update_queue("SC1", 5, 7)

    assert abs(z1 - 0.0) < 1e-9

    # SC2: 10 arrivals, 4 completions.
    z2 = fairness.update_queue("SC2", 10, 4)

    assert abs(z2 - 4.0) < 1e-9

    # Verify independent queues.
    assert fairness.get_queue("SC1") == 0.0
    assert fairness.get_queue("SC2") == 4.0

    # Verify that queues persist until explicitly reset.
    fairness.update_queue("SC2", 0, 0)
    assert fairness.get_queue("SC2") == 4.0

    print("FAIRNESS MANAGER TEST PASSED")


if __name__ == "__main__":
    test_fairness_manager()
