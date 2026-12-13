class EpochManager:

    def __init__(self, epoch_length):

        self.epoch_length = epoch_length

        self.current_epoch = 0
        self.current_slot = 0

    def is_new_epoch(self):

        return self.current_slot % self.epoch_length == 0

    def update_slot(self):

        self.current_slot += 1

    def update_epoch(self):

        self.current_epoch += 1