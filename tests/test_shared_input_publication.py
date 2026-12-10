"""Gate tiny shared-array copies to expose lock blocking without a benchmark."""
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
from algorithm.execution.processes.registration_process import SharedBoardInputs, SharedMemoryPool


class SharedPublicationTests(unittest.TestCase):
    def owner(self):
        owner=SharedBoardInputs();owner.acquire()
        def cleanup():
            owner.close()
            while owner._leases:owner.release()
        self.addCleanup(cleanup)
        return owner

    def test_slow_copy_does_not_block_new_leases_or_unrelated_buffers(self):
        owner=self.owner()
        source=np.ones((3,4),np.uint16)
        entered,gate=threading.Event(),threading.Event()
        original=np.copyto
        def copy(destination,value):
            if value is source:
                entered.set()
                if not gate.wait(5):raise TimeoutError('copy gate')
            return original(destination,value)
        with ThreadPoolExecutor(3) as pool,patch('numpy.copyto',new=copy):
            slow=pool.submit(owner.prepare_named,dict(depth=source))
            try:
                self.assertTrue(entered.wait(2))
                pool.submit(owner.acquire).result(2)
                owner.release()
                other=pool.submit(owner.prepare_named,dict(gray=np.ones((2,3),np.uint8)))
                self.assertIn('gray',other.result(2))
                self.assertFalse(slow.done())
            finally:gate.set()
            self.assertIn('depth',slow.result(2))

    def test_same_buffer_is_published_once_when_two_preparations_race(self):
        owner=self.owner();source=np.ones((3,4),np.uint16)
        entered,gate,second_entered=threading.Event(),threading.Event(),threading.Event()
        original=np.copyto;copies=[]
        def copy(destination,value):
            copies.append(1);entered.set()
            if not gate.wait(5):raise TimeoutError('copy gate')
            return original(destination,value)
        def second():
            second_entered.set()
            return owner.prepare_named(dict(depth=source))
        with ThreadPoolExecutor(2) as pool,patch('numpy.copyto',new=copy):
            first=pool.submit(owner.prepare_named,dict(depth=source))
            try:
                self.assertTrue(entered.wait(2))
                another=pool.submit(second)
                self.assertTrue(second_entered.wait(2));self.assertFalse(another.done())
            finally:gate.set()
            self.assertEqual(first.result(2),another.result(2))
        self.assertEqual(1,len(copies));self.assertEqual(1,len(owner._blocks))

    def test_close_during_copy_discards_unpublished_handle_without_leak(self):
        owner=self.owner();source=np.ones((3,4),np.uint16)
        entered,gate=threading.Event(),threading.Event();names=[]
        original=np.copyto
        def copy(destination,value):
            entered.set()
            if not gate.wait(5):raise TimeoutError('copy gate')
            return original(destination,value)
        def create(*args,**kwargs):
            handle=SharedMemory(*args,**kwargs);names.append(handle.name);return handle
        with ThreadPoolExecutor(2) as pool,patch('numpy.copyto',new=copy), \
                patch('algorithm.execution.processes.registration_process.SharedMemory',side_effect=create):
            pending=pool.submit(owner.prepare_named,dict(depth=source))
            try:
                self.assertTrue(entered.wait(2))
                pool.submit(owner.close).result(2)
                with self.assertRaises(RuntimeError):owner.acquire()
            finally:gate.set()
            with self.assertRaisesRegex(RuntimeError,'released'):pending.result(2)
        self.assertEqual({},owner._blocks)
        for name in names:
            with self.assertRaises(FileNotFoundError):SharedMemory(name=name)


class SharedMemoryPoolTests(unittest.TestCase):
    def test_pool_reuses_prefaulted_blocks_across_boards_and_unlinks_on_close(self):
        pool = SharedMemoryPool(max_blocks=4, max_bytes=16 * 1024 * 1024, min_bytes=65536)
        self.addCleanup(pool.close)
        arr1 = np.full((256, 512), 7, dtype=np.uint8)
        arr2 = np.full((256, 512), 42, dtype=np.uint8)

        first = SharedBoardInputs(memory_pool=pool)
        first.acquire()
        desc1 = first.prepare_named({"src": arr1})["src"]
        first.close()
        first.release()
        self.assertEqual(1, pool.stats()["pooled_blocks"])
        self.assertEqual(0, pool.stats()["hits"])
        self.assertEqual(1, pool.stats()["misses"])

        second = SharedBoardInputs(memory_pool=pool)
        second.acquire()
        desc2 = second.prepare_named({"src": arr2})["src"]
        self.assertEqual(desc1["name"], desc2["name"])
        self.assertEqual(1, pool.stats()["hits"])
        reader = SharedMemory(name=desc2["name"])
        try:
            view = np.ndarray(arr2.shape, dtype=arr2.dtype, buffer=reader.buf)
            np.testing.assert_array_equal(arr2, view)
            del view
        finally:
            reader.close()
        second.close()
        second.release()

        pool.close()
        self.assertEqual(0, pool.stats()["pooled_blocks"])
        with self.assertRaises(FileNotFoundError):
            SharedMemory(name=desc2["name"])

    def test_small_blocks_and_discarded_owners_are_not_pooled(self):
        pool = SharedMemoryPool(max_blocks=4, max_bytes=16 * 1024 * 1024, min_bytes=65536)
        self.addCleanup(pool.close)
        small = np.ones((4, 4), dtype=np.uint8)
        owner = SharedBoardInputs(memory_pool=pool)
        owner.acquire()
        small_name = owner.prepare_named({"tiny": small})["tiny"]["name"]
        owner.close()
        owner.release()
        self.assertEqual(0, pool.stats()["pooled_blocks"])
        with self.assertRaises(FileNotFoundError):
            SharedMemory(name=small_name)

        large = np.ones((256, 512), dtype=np.uint8)
        failed = SharedBoardInputs(memory_pool=pool)
        failed.acquire()
        large_name = failed.prepare_named({"big": large})["big"]["name"]
        failed.close(discard=True)
        failed.release()
        self.assertEqual(0, pool.stats()["pooled_blocks"])
        with self.assertRaises(FileNotFoundError):
            SharedMemory(name=large_name)

    def test_pool_close_before_lease_release_still_unlinks_handle(self):
        pool = SharedMemoryPool(max_blocks=4, max_bytes=16 * 1024 * 1024, min_bytes=65536)
        owner = SharedBoardInputs(memory_pool=pool)
        owner.acquire()
        name = owner.prepare_named({"big": np.ones((256, 512), dtype=np.uint8)})["big"]["name"]
        owner.close()
        pool.close()
        # Handle still alive until active lease releases
        owner.release()
        with self.assertRaises(FileNotFoundError):
            SharedMemory(name=name)


if __name__=='__main__':unittest.main()
