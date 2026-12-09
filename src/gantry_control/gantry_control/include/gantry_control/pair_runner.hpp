#ifndef GANTRY_CONTROL__PAIR_RUNNER_HPP_
#define GANTRY_CONTROL__PAIR_RUNNER_HPP_

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>

namespace gantry_control
{

/**
 * Runs two jobs at the same time: job A on the calling thread, job B on one
 * persistent worker thread, and returns when both are done.
 *
 * Used to overlap the two motors' SC4-HUB transactions. sFoundation allows
 * several commands in flight on one port, so two blocking calls issued from
 * different threads share the network instead of waiting for each other.
 *
 * The worker is created by the thread that constructs the runner and inherits
 * its scheduling policy (SCHED_FIFO when launched with controller_rt:=true).
 * Calls to run() are serialized, so callers on different threads are safe.
 * An exception thrown by either job is rethrown by run() after both finish
 * (job A's first).
 */
class PairRunner
{
public:
  PairRunner()
  : worker_([this] {loop();}) {}

  ~PairRunner()
  {
    {
      std::lock_guard<std::mutex> lk(m_);
      quit_ = true;
      has_job_ = true;
    }
    cv_.notify_all();
    worker_.join();
  }

  PairRunner(const PairRunner &) = delete;
  PairRunner & operator=(const PairRunner &) = delete;

  void run(const std::function<void()> & a, const std::function<void()> & b)
  {
    std::lock_guard<std::mutex> call_lock(call_m_);
    {
      std::lock_guard<std::mutex> lk(m_);
      job_ = &b;
      err_ = nullptr;
      done_ = false;
      has_job_ = true;
    }
    cv_.notify_all();

    std::exception_ptr err_a;
    try {
      a();
    } catch (...) {
      err_a = std::current_exception();
    }

    std::exception_ptr err_b;
    {
      std::unique_lock<std::mutex> lk(m_);
      done_cv_.wait(lk, [this] {return done_;});
      err_b = err_;
      job_ = nullptr;
    }
    if (err_a) {
      std::rethrow_exception(err_a);
    }
    if (err_b) {
      std::rethrow_exception(err_b);
    }
  }

private:
  void loop()
  {
    while (true) {
      const std::function<void()> * job = nullptr;
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] {return has_job_;});
        if (quit_) {
          return;
        }
        has_job_ = false;
        job = job_;
      }
      std::exception_ptr err;
      try {
        (*job)();
      } catch (...) {
        err = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lk(m_);
        err_ = err;
        done_ = true;
      }
      done_cv_.notify_all();
    }
  }

  std::mutex call_m_;
  std::mutex m_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  const std::function<void()> * job_ = nullptr;
  std::exception_ptr err_;
  bool has_job_ = false;
  bool done_ = false;
  bool quit_ = false;
  std::thread worker_;
};

}  // namespace gantry_control

#endif  // GANTRY_CONTROL__PAIR_RUNNER_HPP_
