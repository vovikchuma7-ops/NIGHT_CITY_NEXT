"""Process-local lock tests. No CUDA, model or user configuration required."""
import asyncio
import threading
import unittest
from unittest.mock import patch

from jarvis.core import vram_manager as gpu


class GPULeaseTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(gpu, "_eviction_registry", {}))
        self.enterContext(patch.object(gpu, "_gpu_thread_lock", threading.Lock()))
        self.enterContext(patch.object(gpu, "_gpu_async_lock", None))
        self.enterContext(patch.object(gpu, "_current_owner", None))
        self.enterContext(patch.object(gpu, "flush_gpu"))

    async def test_async_waits_for_thread_and_keeps_event_loop_live(self):
        active, release = threading.Event(), threading.Event()

        def hold():
            with gpu.gpu_exclusive(gpu.GPUResource.FLUX):
                active.set()
                if not release.wait(4):
                    raise TimeoutError()

        async def contender():
            async with await gpu.gpu_exclusive_async(gpu.GPUResource.SF3D):
                return gpu._current_owner

        holder = asyncio.create_task(asyncio.to_thread(hold))
        self.assertTrue(await asyncio.to_thread(active.wait, 2))
        waiter = asyncio.create_task(contender())
        try:
            await asyncio.sleep(0.1)
            self.assertFalse(waiter.done())
            self.assertEqual(gpu._current_owner, gpu.GPUResource.FLUX)
        finally:
            release.set()
            await holder
            owner = await asyncio.wait_for(waiter, 2)
        self.assertEqual(owner, gpu.GPUResource.SF3D)
        self.assertIsNone(gpu._current_owner)

    async def test_thread_cannot_enter_during_async_lease(self):
        def try_lock():
            if gpu._gpu_thread_lock.acquire(blocking=False):
                gpu._gpu_thread_lock.release()
                return True
            return False

        async with await gpu.gpu_exclusive_async(gpu.GPUResource.FLUX):
            self.assertFalse(await asyncio.to_thread(try_lock))
        self.assertTrue(await asyncio.to_thread(try_lock))

    async def test_cancel_waiter_does_not_steal_next_lease(self):
        async def contender():
            async with await gpu.gpu_exclusive_async(gpu.GPUResource.FLUX):
                return True

        async with await gpu.gpu_exclusive_async(gpu.GPUResource.SF3D):
            task = asyncio.create_task(contender())
            await asyncio.sleep(0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(gpu._current_owner, gpu.GPUResource.SF3D)
        self.assertTrue(await asyncio.wait_for(contender(), 2))

    async def test_cancel_while_waiting_for_thread(self):
        async def contender():
            async with await gpu.gpu_exclusive_async(gpu.GPUResource.SF3D):
                return True

        with gpu._gpu_thread_lock:
            task = asyncio.create_task(contender())
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            self.assertTrue(gpu._gpu_thread_lock.locked())
        self.assertTrue(await asyncio.wait_for(contender(), 2))

    async def test_eviction_and_cleanup_errors_release_both_locks(self):
        for callback in ("_evict_others", "flush_gpu", "_restore_others"):
            with self.subTest(callback=callback):
                with patch.object(gpu, callback, side_effect=RuntimeError("fault")):
                    with self.assertRaisesRegex(RuntimeError, "fault"):
                        async with await gpu.gpu_exclusive_async(gpu.GPUResource.FLUX):
                            pass
                self.assertFalse(gpu._gpu_thread_lock.locked())
                self.assertFalse(gpu._get_async_lock().locked())
                self.assertIsNone(gpu._current_owner)

    async def test_cancel_during_restore_does_not_leak_or_release_early(self):
        restoring, finish = threading.Event(), threading.Event()

        def restore(_):
            restoring.set()
            if not finish.wait(4):
                raise TimeoutError()

        async def render():
            async with await gpu.gpu_exclusive_async(gpu.GPUResource.FLUX):
                pass

        with patch.object(gpu, "_restore_others", restore):
            task = asyncio.create_task(render())
            try:
                self.assertTrue(await asyncio.to_thread(restoring.wait, 2))
                task.cancel()
                await asyncio.sleep(0.05)
                self.assertTrue(gpu._gpu_thread_lock.locked())
            finally:
                finish.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
        self.assertFalse(gpu._gpu_thread_lock.locked())
        await asyncio.wait_for(render(), 2)
