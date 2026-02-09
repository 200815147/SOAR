import collections

import numpy as np
from bitarray import bitarray


class SkuManager:

    def __init__(self, max_len, n_sku_types, initial_data=None):
        self._data = collections.defaultdict(int)
        self.max_len = max_len
        self.n_sku_types = n_sku_types
        self.bitset = bitarray(self.n_sku_types + 5)
        self.bitset.setall(0)
        if initial_data is not None:
            assert isinstance(initial_data, list)
            self._data = dict(list(initial_data))
            for k in self._data.keys():
                self.bitset[k] = 1

    def add(self, sku, num: int):
        if num == 0:
            raise ValueError("num != 0")

        self._data[sku] += num
        if num > 0 and self._data[sku] == num:
            self.bitset[sku] = 1
        if num < 0 and self._data[sku] == 0:
            self.bitset[sku] ^= 1
            del self._data[sku]

    def get_obs(self, rl=False):
        result = np.array(list(self._data.items()))
        if result.shape[0] == 0:
            result = np.zeros((self.max_len, 2), dtype=np.int32)
            if rl:
                result[0][0] = self.n_sku_types
                result[0][1] = 1
            return result
        pad = np.zeros((self.max_len - result.shape[0], 2), dtype=np.int32)
        return np.append(result, pad, axis=0)

    def empty(self):
        return not self._data

    def __len__(self):
        return len(self._data)

    def __repr__(self):
        return f"SkuManager({self._data.items()})"

    def __getitem__(self, key):
        return self._data.get(key, 0)

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        if key in self._data:
            del self._data[key]
        else:
            raise KeyError(f"键 '{key}' 不存在")

    def items(self):
        return self._data.items()

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def __iter__(self):
        return iter(self._data)

    def __contains__(self, key):
        return key in self._data

    def get(self, key, default=None):
        return self._data.get(key, default)

    @staticmethod
    def reduce_common(manager1: "SkuManager", manager2: "SkuManager", modify=True):
        swap = False
        # 为了效率，遍历较小的字典
        if len(manager1) > len(manager2):
            swap = True
            manager1, manager2 = manager2, manager1

        skus_to_remove_m1 = []
        skus_to_remove_m2 = []
        result = []
        total = 0

        for sku in manager1._data:
            if sku in manager2._data:
                min_val = min(manager1._data[sku], manager2._data[sku])
                total += min_val

                if modify:
                    manager1._data[sku] -= min_val
                    manager2._data[sku] -= min_val

                    if manager1._data[sku] == 0:
                        skus_to_remove_m1.append(sku)
                    if manager2._data[sku] == 0:
                        skus_to_remove_m2.append(sku)
                result.append((sku, min_val))

        if modify:
            for sku in skus_to_remove_m1:
                del manager1._data[sku]
                manager1.bitset[sku] ^= 1
            for sku in skus_to_remove_m2:
                del manager2._data[sku]
                manager2.bitset[sku] ^= 1

        if swap:
            manager1, manager2 = manager2, manager1
            skus_to_remove_m1, skus_to_remove_m2 = skus_to_remove_m2, skus_to_remove_m1

        return result, total, skus_to_remove_m1, skus_to_remove_m2

    @staticmethod
    def has_common(manager1: "SkuManager", manager2: "SkuManager"):
        return (manager1.bitset & manager2.bitset).any()
