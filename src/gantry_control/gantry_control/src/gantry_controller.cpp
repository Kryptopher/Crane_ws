#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include "gantry_control/gantry_controller.hpp"
#include "pubIscAPI.h"
#include "lnkAccessAPI.h"
#include <functional>
#include <geometry_msgs/msg/transform_stamped.hpp>

using namespace std::chrono_literals;
using std::placeholders::_1;
using std::placeholders::_2;

namespace gantry_control
{

// Static member definition
constexpr double GantryController::JOG_SPEEDS[];

// ============================================================================
// CONSTRUCTOR
// ============================================================================
GantryController::GantryController(const rclcpp::NodeOptions & options)
: Node("gantry_controller", options),
  sys_mgr_(nullptr), port_(nullptr), node_a_(nullptr), node_b_(nullptr),
  teknic_baud_rate_(230400),
  
  current_mode_(Mode::IDLE),
  hardware_initialized_(false), motors_enabled_(false),
  homed_(false), homing_active_(false), homing_status_("idle"),
  homing_phase_(HomingPhase::Idle), pending_run_kind_(PendingRunKind::None),
  mode_before_homing_(Mode::IDLE),
  homing_a_active_seen_(false), homing_b_active_seen_(false),
  auto_home_before_run_(true), homing_mode_(HomingMode::SensorInputs),
  homing_timeout_s_(30.0), homing_sequential_(true), homing_seek_vel_ms_(0.05),
  homing_seek_vx_ms_(-0.05), homing_seek_vy_ms_(-0.05),
  home_back_node_(0), home_left_node_(1),
  home_back_input_b_(false), home_left_input_b_(true),
  home_back_input_active_high_(false), home_left_input_active_high_(true),
  homing_input_debounce_ticks_(5),
  homing_left_debounce_count_(0), homing_back_debounce_count_(0),
  hardware_estop_enable_(true), hardware_estop_node_(1),
  hardware_estop_input_b_(false), hardware_estop_active_high_(false),
  hardware_estop_debounce_ticks_(1), hardware_estop_debounce_count_(0),
  hardware_estop_input_active_(false),
  publish_odom_(true), publish_odom_tf_(true),
  odom_frame_id_("gantry"), odom_child_frame_id_("gantry_cart"),
  estop_active_(false), move_in_progress_(false),
  motor_a_pos_rad_(0), motor_a_vel_rads_(0),
  motor_b_pos_rad_(0), motor_b_vel_rads_(0),
  cart_x_m_(0), cart_y_m_(0), cart_vx_ms_(0), cart_vy_ms_(0),
  cart_vx_measured_ms_(0), cart_vy_measured_ms_(0),
  cart_vx_from_position_ms_(0), cart_vy_from_position_ms_(0),
  last_cart_x_for_velocity_m_(0), last_cart_y_for_velocity_m_(0),
  position_velocity_alpha_(0.25), position_velocity_initialized_(false),
  cart_velocity_source_("measured"),
  motor_velocity_read_every_n_(2), motor_velocity_read_counter_(0),
  home_offset_a_(0), home_offset_b_(0),
  homing_cart_bias_x_(0), homing_cart_bias_y_(0),
  jog_vx_(0), jog_vy_(0), jog_speed_preset_(0),
  joy_enable_held_(false),
  zv_state_(ZvState::IDLE), zv_T_(1.0), zv_zeta_(0.0),
  zv_dir_x_(0), zv_dir_y_(0), zv_button_held_(false),
  mission_target_x_(0), mission_target_y_(0),
  mission_move_vel_ms_(0.10), mission_move_accel_ms2_(0.20),
  traj_index_(0), traj_profile_loaded_(false),
  traj_running_(false), traj_abort_(false),
  traj_realtime_enable_(true), traj_realtime_active_(false),
  timed_profile_armed_(false), precise_profile_timing_(false),
  timed_profile_start_ros_s_(0.0),
  stream_vx_mm_s_(0.0), stream_vy_mm_s_(0.0),
  traj_stream_timeout_s_(0.5),
  traj_write_on_change_only_(false), traj_write_keepalive_s_(0.10),
  traj_write_deadband_mm_s_(0.5),
  last_sent_traj_vx_ms_(0.0), last_sent_traj_vy_ms_(0.0),
  last_sent_traj_velocity_valid_(false),
  workspace_limit_m_(1.0), workspace_limit_enable_(true),
  workspace_limit_tripped_(false),
  payload_position_limit_m_(1.0), payload_limit_tripped_(false),
  payload_limit_monitor_enable_(false),
  last_read_ms_(0), last_write_ms_(0),
  last_pos_a_read_ms_(0), last_pos_b_read_ms_(0),
  last_vel_a_read_ms_(0), last_vel_b_read_ms_(0),
  last_read_math_ms_(0),
  error_count_(0),
  stack_pose_publish_hz_(100.0), stack_pose_sync_adaptive_(false),
  measured_state_rate_hz_(0.0)
{
  RCLCPP_INFO(get_logger(), "═══════════════════════════════════════════");
  RCLCPP_INFO(get_logger(), "  CoreXY Gantry Controller v2.0");
  RCLCPP_INFO(get_logger(), "  Stein Lab — LSU");
  RCLCPP_INFO(get_logger(), "═══════════════════════════════════════════");

  // ── Publishers ──
  state_pub_ = create_publisher<gantry_control::msg::GantryState>("/gantry/state", 10);
  joint_state_pub_ = create_publisher<sensor_msgs::msg::JointState>("/joint_states", 10);
  odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("/gantry/odom", 10);
  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
  traj_cmd_pub_ = create_publisher<gantry_control::msg::TrajCmd>("/traj_cmd", 10);
  read_timing_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(
    "/gantry/read_timing", 10);
  traj_latency_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(
    "/gantry/traj_latency", 10);
  home_sensors_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(
    "/gantry/home_sensors", 10);
  motor_cmd_status_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(
    "/gantry/motor_cmd_status", 10);

  // ── Subscribers ──
  joy_sub_ = create_subscription<sensor_msgs::msg::Joy>(
    "/joy", 10, std::bind(&GantryController::joy_callback, this, _1));

  traj_cmd_sub_ = create_subscription<gantry_control::msg::TrajCmd>(
    "/traj_cmd", 10, std::bind(&GantryController::traj_cmd_callback, this, _1));

  // ── Services ──
  set_mode_srv_ = create_service<gantry_control::srv::SetMode>(
    "/gantry/set_mode",
    std::bind(&GantryController::set_mode_callback, this, _1, _2));

  move_to_srv_ = create_service<gantry_control::srv::MoveTo>(
    "/gantry/move_to",
    std::bind(&GantryController::move_to_callback, this, _1, _2));

  estop_srv_ = create_service<std_srvs::srv::Trigger>(
    "/gantry/estop",
    std::bind(&GantryController::estop_callback, this, _1, _2));

  clear_estop_srv_ = create_service<std_srvs::srv::Trigger>(
    "/gantry/clear_estop",
    std::bind(&GantryController::clear_estop_callback, this, _1, _2));

  enable_srv_ = create_service<std_srvs::srv::Trigger>(
    "/gantry/enable",
    std::bind(&GantryController::enable_callback, this, _1, _2));

  disable_srv_ = create_service<std_srvs::srv::Trigger>(
    "/gantry/disable",
    std::bind(&GantryController::disable_callback, this, _1, _2));

  force_home_srv_ = create_service<std_srvs::srv::Trigger>(
    "/gantry/force_home",
    std::bind(&GantryController::force_home_callback, this, _1, _2));

  execute_timed_profile_srv_ =
    create_service<gantry_control::srv::ExecuteTimedProfile>(
    "/gantry/execute_timed_profile",
    std::bind(
      &GantryController::execute_timed_profile_callback, this, _1, _2));

  // ── Hardware connection parameters ──
  // Must be declared before init_hardware(), because the SC4-HUB baud rate is
  // selected while opening the Teknic port.
  declare_parameter("teknic_baud_rate", 230400);
  teknic_baud_rate_ = static_cast<int>(get_parameter("teknic_baud_rate").as_int());
  if (teknic_baud_rate_ != MN_BAUD_12X && teknic_baud_rate_ != MN_BAUD_24X &&
    teknic_baud_rate_ != MN_BAUD_48X && teknic_baud_rate_ != MN_BAUD_96X)
  {
    RCLCPP_WARN(
      get_logger(),
      "Unsupported SC4-HUB baud rate %d; using 115200. Valid: 115200, 230400, 460800, 921600.",
      teknic_baud_rate_);
    teknic_baud_rate_ = MN_BAUD_12X;
  }
  if (teknic_baud_rate_ > MN_BAUD_24X) {
    // Measured on the lab PC (ops/sc4_bench/RESULTS.md): the nodes accept 460800 and
    // 921600, but Teknic documents the SC-HUB only up to 230400.
    RCLCPP_WARN(
      get_logger(),
      "SC4-HUB baud %d is above Teknic's documented 230400 (bench-tested only)",
      teknic_baud_rate_);
  }
  // Commands in flight on the port. The library default is 3; overlapped motor
  // I/O (parallel_motor_io) gains more with 6. 0 keeps the default.
  declare_parameter("teknic_cmd_queue_limit", 0);
  teknic_cmd_queue_limit_ = std::clamp(
    static_cast<int>(get_parameter("teknic_cmd_queue_limit").as_int()), 0, 14);
  // Overlap motor A and motor B transactions (positions, velocities, E-stop
  // input, velocity writes) on two threads.
  declare_parameter("parallel_motor_io", false);
  parallel_motor_io_ = get_parameter("parallel_motor_io").as_bool();
  // Control loop rate. Each velocity write takes a move buffer in the drive, and
  // the drives retire at most about 330 per second, so stay well below that.
  declare_parameter("control_rate_hz", 100.0);
  control_rate_hz_ = get_parameter("control_rate_hz").as_double();
  // 200 Hz is the tested ceiling: at 250 Hz a continuously changing velocity
  // stream overflowed motor A's 16-move buffer (ops/sc4_bench/RESULTS.md, run C).
  if (!(control_rate_hz_ >= 20.0 && control_rate_hz_ <= 200.0)) {
    RCLCPP_ERROR(get_logger(),
      "control_rate_hz %.1f out of range 20-200 (above 200 Hz the drives' "
      "move buffers overflow); using 100", control_rate_hz_);
    control_rate_hz_ = 100.0;
  }
  // Skip velocity writes that repeat the last accepted command. Repeated
  // identical commands right after a stop queue up in the drives' 16-move
  // buffers at 200 Hz and above (measured: buffer full ~60 ms after the
  // stabilizer finished at 200 Hz). A keepalive write is still sent.
  declare_parameter("velocity_write_on_change", false);
  declare_parameter("velocity_write_keepalive_s", 0.1);
  velocity_write_on_change_ = get_parameter("velocity_write_on_change").as_bool();
  velocity_write_keepalive_s_ = std::clamp(
    get_parameter("velocity_write_keepalive_s").as_double(), 0.01, 1.0);
  // ClearPath drives finish a velocity move below a few counts/s only after
  // moving about one count, and a zero move after one may never report done.
  // Streamed shapes ramp through such speeds at every start, end and zero
  // crossing, so moves piled up in the 16-move queue (2026-12-10: 17,000
  // commands dropped; reproduced on the bench, ops/sc4_bench RESULTS.md §7).
  // Per-motor speeds below half of this are sent as zero and those between
  // half and the full value are raised to it, so the drive only sees zero or
  // >= 25 counts/s (0.8 mm/s of belt). 0 restores the previous behaviour.
  declare_parameter("velocity_deadband_cps", 25.0);
  velocity_deadband_cps_ = std::clamp(
    get_parameter("velocity_deadband_cps").as_double(), 0.0, 200.0);
  if (parallel_motor_io_) {
    // Created here so the worker inherits this thread's scheduling (chrt -f 50).
    motor_io_runner_ = std::make_unique<PairRunner>();
  }

  // ── Initialize hardware ──
  if (!init_hardware()) {
    RCLCPP_FATAL(get_logger(), "Hardware initialization failed!");
    return;
  }

  // ── Parameters ──
  // zv_T: shaper impulse spacing (s), i.e. pi / omega_d. Can be pushed live by
  // an adaptive sway-frequency identification node (see scripts/adaptive_id_player.py).
  // zv_zeta: payload damping ratio used to compute the robust ZVD amplitudes.
  declare_parameter("zv_T", 1.0);
  declare_parameter("zv_zeta", 0.0);
  zv_T_ = get_parameter("zv_T").as_double();
  zv_zeta_ = get_parameter("zv_zeta").as_double();
  RCLCPP_INFO(get_logger(), "ZVD shaper params: T=%.3fs zeta=%.3f", zv_T_, zv_zeta_);

  declare_parameter("workspace_limit_m", 1.0);
  declare_parameter("workspace_limit_enable", true);
  workspace_limit_m_ = get_parameter("workspace_limit_m").as_double();
  workspace_limit_enable_ = get_parameter("workspace_limit_enable").as_bool();
  if (workspace_limit_enable_) {
    RCLCPP_INFO(get_logger(),
                "Workspace limit: |x|, |y| ≤ %.3f m (gantry encoders) → E-STOP",
                workspace_limit_m_);
  }

  declare_parameter("traj_realtime_enable", true);
  declare_parameter("traj_stream_timeout_s", 0.5);
  declare_parameter("traj_write_on_change_only", false);
  declare_parameter("traj_write_keepalive_s", 0.10);
  declare_parameter("traj_write_deadband_mm_s", 0.5);
  traj_realtime_enable_ = get_parameter("traj_realtime_enable").as_bool();
  traj_stream_timeout_s_ = get_parameter("traj_stream_timeout_s").as_double();
  traj_write_on_change_only_ = get_parameter("traj_write_on_change_only").as_bool();
  traj_write_keepalive_s_ = std::max(0.0, get_parameter("traj_write_keepalive_s").as_double());
  traj_write_deadband_mm_s_ = std::max(0.0, get_parameter("traj_write_deadband_mm_s").as_double());
  RCLCPP_INFO(get_logger(), "TRAJ realtime STREAM: %s",
              traj_realtime_enable_ ? "enabled" : "disabled (buffered only)");
  RCLCPP_INFO(
    get_logger(),
    "TRAJ motor writes: %s; keepalive=%.3fs deadband=%.2fmm/s",
    traj_write_on_change_only_ ? "on command change + keepalive" : "every control loop",
    traj_write_keepalive_s_, traj_write_deadband_mm_s_);

  declare_parameter("homing_mode", "sensor_inputs");
  declare_parameter("auto_home_before_run", true);
  declare_parameter("homing_timeout_s", 30.0);
  declare_parameter("homing_sequential", true);
  declare_parameter("homing_seek_vel_ms", 0.05);
  declare_parameter("homing_seek_vx_ms", -0.05);
  declare_parameter("homing_seek_vy_ms", -0.05);
  declare_parameter("home_left_node", 0);
  declare_parameter("home_left_input", "a");
  declare_parameter("home_back_node", 1);
  declare_parameter("home_back_input", "b");
  declare_parameter("home_back_input_active_high", false);
  declare_parameter("home_left_input_active_high", true);
  declare_parameter("homing_input_debounce_ticks", 5);
  declare_parameter("hardware_estop_enable", true);
  declare_parameter("hardware_estop_node", 1);
  declare_parameter("hardware_estop_input", "a");
  declare_parameter("hardware_estop_active_high", false);
  declare_parameter("hardware_estop_debounce_ticks", 1);

  const std::string homing_mode_str = get_parameter("homing_mode").as_string();
  homing_mode_ = (homing_mode_str == "teknic_homing")
    ? HomingMode::TeknicHoming : HomingMode::SensorInputs;
  auto_home_before_run_ = get_parameter("auto_home_before_run").as_bool();
  homing_timeout_s_ = get_parameter("homing_timeout_s").as_double();
  homing_sequential_ = get_parameter("homing_sequential").as_bool();
  homing_seek_vel_ms_ = get_parameter("homing_seek_vel_ms").as_double();
  homing_seek_vx_ms_ = get_parameter("homing_seek_vx_ms").as_double();
  homing_seek_vy_ms_ = get_parameter("homing_seek_vy_ms").as_double();
  home_left_node_ = static_cast<size_t>(get_parameter("home_left_node").as_int());
  home_back_node_ = static_cast<size_t>(get_parameter("home_back_node").as_int());
  {
    const std::string in = get_parameter("home_left_input").as_string();
    home_left_input_b_ = (in == "b" || in == "B");
  }
  {
    const std::string in = get_parameter("home_back_input").as_string();
    home_back_input_b_ = (in == "b" || in == "B");
  }
  home_back_input_active_high_ = get_parameter("home_back_input_active_high").as_bool();
  home_left_input_active_high_ = get_parameter("home_left_input_active_high").as_bool();
  homing_input_debounce_ticks_ =
    std::max(1, static_cast<int>(get_parameter("homing_input_debounce_ticks").as_int()));
  hardware_estop_enable_ = get_parameter("hardware_estop_enable").as_bool();
  hardware_estop_node_ =
    static_cast<size_t>(get_parameter("hardware_estop_node").as_int());
  {
    const std::string in = get_parameter("hardware_estop_input").as_string();
    hardware_estop_input_b_ = (in == "b" || in == "B");
  }
  hardware_estop_active_high_ = get_parameter("hardware_estop_active_high").as_bool();
  hardware_estop_debounce_ticks_ = std::max(
    1, static_cast<int>(get_parameter("hardware_estop_debounce_ticks").as_int()));

  RCLCPP_INFO(get_logger(),
              "Homing mode=%s auto_before_run=%s timeout=%.0fs "
              "seek speed from mission_move_vel_ms, seek dir X=%s Y=%s "
              "(sign of homing_seek_vx_ms/homing_seek_vy_ms) "
              "left=node%zu in%c back=node%zu in%c back_at=%s left_at=%s",
              homing_mode_ == HomingMode::SensorInputs ? "sensor_inputs" : "teknic_homing",
              auto_home_before_run_ ? "yes" : "no",
              homing_timeout_s_,
              homing_seek_vx_ms_ >= 0.0 ? "+X" : "-X",
              homing_seek_vy_ms_ >= 0.0 ? "+Y" : "-Y",
              home_left_node_, home_left_input_b_ ? 'B' : 'A',
              home_back_node_, home_back_input_b_ ? 'B' : 'A',
              home_back_input_active_high_ ? "high" : "low",
              home_left_input_active_high_ ? "high" : "low");
  RCLCPP_INFO(
    get_logger(),
    "Hardware E-stop backup=%s node%zu in%c active-%s debounce=%d tick(s); "
    "physical release + explicit clear required",
    hardware_estop_enable_ ? "enabled" : "disabled",
    hardware_estop_node_, hardware_estop_input_b_ ? 'B' : 'A',
    hardware_estop_active_high_ ? "high" : "low",
    hardware_estop_debounce_ticks_);

  declare_parameter("payload_position_limit_mm", 1000.0);
  declare_parameter("payload_limit_monitor_enable", false);
  payload_position_limit_m_ =
    get_parameter("payload_position_limit_mm").as_double() / 1000.0;
  payload_limit_monitor_enable_ =
    get_parameter("payload_limit_monitor_enable").as_bool();

  declare_parameter("mission_move_vel_ms", 0.10);
  declare_parameter("mission_move_accel_ms2", 0.20);
  mission_move_vel_ms_ = get_parameter("mission_move_vel_ms").as_double();
  mission_move_accel_ms2_ = get_parameter("mission_move_accel_ms2").as_double();
  mission_move_vel_ms_ = std::clamp(mission_move_vel_ms_, 0.01, MAX_VEL_MS);
  mission_move_accel_ms2_ = std::clamp(mission_move_accel_ms2_, 0.05, 2.0);
  RCLCPP_INFO(get_logger(),
              "MISSION move limits: vel=%.3f m/s accel=%.3f m/s²",
              mission_move_vel_ms_, mission_move_accel_ms2_);
  // Accept runtime updates so each experiment run can command its own speed.
  // Unknown parameter names fall through untouched (successful=true).
  param_cb_handle_ = add_on_set_parameters_callback(
    [this](const std::vector<rclcpp::Parameter> & params) {
      rcl_interfaces::msg::SetParametersResult result;
      result.successful = true;
      for (const auto & p : params) {
        if (p.get_name() == "mission_move_vel_ms") {
          mission_move_vel_ms_ = std::clamp(p.as_double(), 0.01, MAX_VEL_MS);
          RCLCPP_INFO(get_logger(), "mission_move_vel_ms → %.3f m/s",
                      mission_move_vel_ms_);
        } else if (p.get_name() == "mission_move_accel_ms2") {
          mission_move_accel_ms2_ = std::clamp(p.as_double(), 0.05, 2.0);
          RCLCPP_INFO(get_logger(), "mission_move_accel_ms2 → %.3f m/s²",
                      mission_move_accel_ms2_);
        }
      }
      return result;
    });
  if (payload_limit_monitor_enable_) {
    payload_pose_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/payload/pose", rclcpp::SensorDataQoS(),
      std::bind(&GantryController::payload_pose_callback, this, _1));
    RCLCPP_INFO(get_logger(),
                "Payload limit monitor: |x|,|z| ≤ %.0f mm on /payload/pose → E-STOP",
                payload_position_limit_m_ * 1000.0);
  }

  declare_parameter("publish_odom", true);
  declare_parameter("publish_odom_tf", true);
  declare_parameter("odom_frame_id", "gantry");
  declare_parameter("odom_child_frame_id", "gantry_cart");
  publish_odom_ = get_parameter("publish_odom").as_bool();
  publish_odom_tf_ = get_parameter("publish_odom_tf").as_bool();
  odom_frame_id_ = get_parameter("odom_frame_id").as_string();
  odom_child_frame_id_ = get_parameter("odom_child_frame_id").as_string();
  RCLCPP_INFO(get_logger(),
              "Gantry odometry: /gantry/odom frame=%s child=%s tf=%s",
              odom_frame_id_.c_str(), odom_child_frame_id_.c_str(),
              publish_odom_tf_ ? "yes" : "no");

  declare_parameter("joy_axis_sign_x", -1.0);
  declare_parameter("joy_axis_sign_y", 1.0);
  joy_axis_sign_x_ = get_parameter("joy_axis_sign_x").as_double();
  joy_axis_sign_y_ = get_parameter("joy_axis_sign_y").as_double();
  RCLCPP_INFO(get_logger(),
              "Joystick signs: stick→(+X right, +Y up) = (%.0f, %.0f) × raw axes",
              joy_axis_sign_x_, joy_axis_sign_y_);

  declare_parameter("stack_pose_publish_hz", 100.0);
  declare_parameter("stack_pose_sync_adaptive", false);
  stack_pose_publish_hz_ = get_parameter("stack_pose_publish_hz").as_double();
  stack_pose_publish_hz_ = std::clamp(stack_pose_publish_hz_, 5.0, 200.0);
  stack_pose_sync_adaptive_ = get_parameter("stack_pose_sync_adaptive").as_bool();
  last_state_publish_time_ = std::chrono::steady_clock::now();

  declare_parameter("cart_velocity_source", "measured");
  declare_parameter("motor_velocity_read_every_n", 2);
  declare_parameter("position_velocity_alpha", 0.25);
  cart_velocity_source_ = get_parameter("cart_velocity_source").as_string();
  if (cart_velocity_source_ != "measured" && cart_velocity_source_ != "position") {
    RCLCPP_WARN(
      get_logger(),
      "Unknown cart_velocity_source '%s'; using measured. Valid values: measured, position.",
      cart_velocity_source_.c_str());
    cart_velocity_source_ = "measured";
  }
  motor_velocity_read_every_n_ = std::max(
    1, static_cast<int>(get_parameter("motor_velocity_read_every_n").as_int()));
  position_velocity_alpha_ = std::clamp(
    get_parameter("position_velocity_alpha").as_double(), 0.0, 1.0);
  RCLCPP_INFO(
    get_logger(),
    "Cart velocity source: %s; Teknic VelMeasured read every %d control loop(s); "
    "position velocity alpha=%.2f",
    cart_velocity_source_.c_str(), motor_velocity_read_every_n_, position_velocity_alpha_);

  // ── Timers ──
  // 100 Hz control loop (jog, homing, mission)
  control_timer_ = create_wall_timer(
    std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(1.0 / control_rate_hz_)),
    std::bind(&GantryController::control_loop, this));
  RCLCPP_INFO(
    get_logger(),
    "Control loop %.1f Hz; motor I/O %s; velocity writes %s (deadband %.0f counts/s); "
    "SC4 commands in flight %s; "
    "baud %d; homing debounce %.1f ms, E-stop debounce %.1f ms",
    control_rate_hz_, parallel_motor_io_ ? "parallel (A || B)" : "sequential",
    velocity_write_on_change_ ? "on change (+keepalive)" : "every cycle",
    velocity_deadband_cps_,
    teknic_cmd_queue_limit_ > 0 ? std::to_string(teknic_cmd_queue_limit_).c_str() : "default (3)",
    teknic_baud_rate_,
    1000.0 * homing_input_debounce_ticks_ / control_rate_hz_,
    1000.0 * hardware_estop_debounce_ticks_ / control_rate_hz_);
  // 10 Hz home-sensor diagnostics for wiring/polarity verification
  home_sensors_timer_ = create_wall_timer(
    100ms, std::bind(&GantryController::publish_home_sensors, this));
  if (stack_pose_sync_adaptive_) {
    pose_sync_hz_sub_ = create_subscription<std_msgs::msg::Float64>(
      "/stack/pose_sync_hz", rclcpp::QoS(1).reliable(),
      std::bind(&GantryController::pose_sync_hz_callback, this, std::placeholders::_1));
    RCLCPP_INFO(get_logger(),
                "State publish: adaptive in control loop via /stack/pose_sync_hz "
                "(bootstrap %.1f Hz, min 20 Hz for UI)",
                stack_pose_publish_hz_);
  } else {
    reset_state_timer(stack_pose_publish_hz_);
    RCLCPP_INFO(get_logger(),
                "State publish: fixed %.1f Hz (/gantry/state, odom, joint_states)",
                stack_pose_publish_hz_);
  }

  last_cmd_time_ = std::chrono::steady_clock::now();

  RCLCPP_INFO(get_logger(), "Controller ready. Call /gantry/enable then /gantry/set_mode");
  RCLCPP_INFO(get_logger(), "Modes: IDLE, HOME, JOG, CSV, TRAJ, MISSION, ZV_JOG");
}

// ============================================================================
// DESTRUCTOR
// ============================================================================
GantryController::~GantryController()
{
  shutdown_for_exit();
}

void GantryController::shutdown_for_exit()
{
  static bool done = false;
  if (done) {
    return;
  }
  done = true;

  RCLCPP_WARN(
    get_logger(),
    "========== SHUTDOWN: zeroing velocity, disabling motors, closing hardware ==========");

  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    traj_running_ = false;
    clear_traj_profile();
    move_in_progress_ = false;
    deferred_move_ = false;
    drive_stop_pending_ = false;
    current_mode_ = Mode::IDLE;
    jog_vx_ = 0.0;
    jog_vy_ = 0.0;
    joy_enable_held_ = false;

    if (hardware_initialized_ && motors_enabled_ && !estop_active_) {
      try {
        send_velocity_synced(0.0, 0.0);
      } catch (...) {}
    }
    disable_motors();
    shutdown_hardware();
  }

  RCLCPP_WARN(get_logger(), "========== Gantry controller exit complete ==========");
}

// ============================================================================
// MAIN CONTROL LOOP (100Hz)
// ============================================================================
void GantryController::begin_drive_stop(const char * reason)
{
  // NodeStop(RAMP_AT_DECEL) flushes the drive move queue and ramps to zero
  // at the active deceleration; it does not latch.
  try {
    node_a_->Motion.NodeStop(STOP_TYPE_RAMP_AT_DECEL);
    node_b_->Motion.NodeStop(STOP_TYPE_RAMP_AT_DECEL);
  } catch (...) {
    error_count_++;
  }
  drive_stop_pending_ = true;
  drive_stop_still_cycles_ = 0;
  drive_stop_deadline_ = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  RCLCPP_WARN(get_logger(),
    "%s: stopping the drives (queue flushed); "
    "commands resume once both axes are still", reason);
}

bool GantryController::drive_stop_wait_done()
{
  if (!drive_stop_pending_) return true;
  const double still_mm_s = 1.0;
  const bool still =
    std::abs(cart_vx_from_position_ms_) * 1000.0 < still_mm_s &&
    std::abs(cart_vy_from_position_ms_) * 1000.0 < still_mm_s;
  drive_stop_still_cycles_ = still ? drive_stop_still_cycles_ + 1 : 0;
  // About 30 ms of stillness, whatever the control rate.
  const int needed = std::max(3, static_cast<int>(std::ceil(0.03 * control_rate_hz_)));
  const bool timed_out = std::chrono::steady_clock::now() > drive_stop_deadline_;
  if (drive_stop_still_cycles_ < needed && !timed_out) return false;
  if (timed_out) {
    RCLCPP_WARN(get_logger(),
      "Drives not confirmed still 3 s after the MISSION stop; resuming commands");
  } else {
    RCLCPP_INFO(get_logger(), "MISSION stop complete; commands resumed");
  }
  drive_stop_pending_ = false;
  invalidate_velocity_write_cache();
  if (deferred_move_) {
    deferred_move_ = false;
    if (current_mode_ == Mode::MISSION && homed_) {
      start_mission_move(deferred_move_x_, deferred_move_y_);
    } else {
      move_in_progress_ = false;
    }
  }
  return true;
}

void GantryController::control_loop()
{
  if (!hardware_initialized_) return;
  // Check the physical E-stop before encoder reads, workspace checks, or any
  // operating-mode command. An active-low/open circuit immediately issues
  // NodeStop to both axes and latches estop_active_.
  auto t0 = std::chrono::steady_clock::now();
  if (parallel_motor_io_ && hardware_estop_enable_) {
    // The E-stop input is read inside its node's job, overlapped with the
    // encoder reads, and acted on here before any workspace check or command.
    const int estop_pre = read_encoders(true);
    monitor_hardware_estop(estop_pre < 0 ? 1 : estop_pre);
  } else {
    monitor_hardware_estop();
    t0 = std::chrono::steady_clock::now();
    // ── Read motor encoders first (PosnMeasured) for state + TRAJ PLAYBACK log ──
    read_encoders();
  }
  auto t1 = std::chrono::steady_clock::now();
  last_read_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (motors_enabled_ && workspace_limit_enable_) {
    check_workspace_position();
  }
  // ── Execute mode (motor commands) ──
  if (!estop_active_ && motors_enabled_ && drive_stop_wait_done()) {
    switch (current_mode_) {
      case Mode::IDLE:    execute_idle();    break;
      case Mode::HOMING:  execute_homing();  break;
      case Mode::JOG:     execute_jog();     break;
      case Mode::CSV:     execute_csv();     break;
      case Mode::TRAJ:    execute_traj();    break;
      case Mode::MISSION: execute_mission(); break;
      case Mode::ZV_JOG: execute_zv_jog(); break;
    }
  }
  auto t2 = std::chrono::steady_clock::now();
  last_write_ms_ = std::chrono::duration<double, std::milli>(t2 - t1).count();

  if (stack_pose_sync_adaptive_) {
    publish_state_if_due();
  }
}
// ============================================================================
// STATE PUBLISHER (stack_pose_publish_hz)
// ============================================================================
void GantryController::publish_state()
{
  if (!hardware_initialized_) return;

  const auto now_tp = std::chrono::steady_clock::now();
  const double dt_s = std::chrono::duration<double>(now_tp - last_state_publish_time_).count();
  last_state_publish_time_ = now_tp;
  if (dt_s > 1e-6) {
    const double inst_hz = 1.0 / dt_s;
    if (measured_state_rate_hz_ < 1.0) {
      measured_state_rate_hz_ = inst_hz;
    } else {
      measured_state_rate_hz_ = 0.9 * measured_state_rate_hz_ + 0.1 * inst_hz;
    }
  }

  std::lock_guard<std::mutex> lock(state_mutex_);

  // ── Gantry state ──
  auto state_msg = gantry_control::msg::GantryState();
  state_msg.header.stamp = now();
  state_msg.x = cart_x_m_;
  state_msg.y = cart_y_m_;
  state_msg.vx = cart_vx_ms_;
  state_msg.vy = cart_vy_ms_;
  state_msg.motor_a_position = motor_a_pos_rad_;
  state_msg.motor_a_velocity = motor_a_vel_rads_;
  state_msg.motor_b_position = motor_b_pos_rad_;
  state_msg.motor_b_velocity = motor_b_vel_rads_;
  state_msg.mode = mode_to_string(current_mode_);
  state_msg.homed = homed_;
  state_msg.homing_active = homing_active_;
  state_msg.homing_status = homing_status_;
  state_msg.move_done = !move_in_progress_;
  state_msg.enabled = motors_enabled_;
  state_msg.estop = estop_active_;
  state_msg.read_time_ms = last_read_ms_;
  state_msg.write_time_ms = last_write_ms_;
  state_msg.error_count = error_count_;
  state_msg.loop_rate_hz = measured_state_rate_hz_;
  state_pub_->publish(state_msg);

  auto timing_msg = std_msgs::msg::Float64MultiArray();
  timing_msg.layout.dim.resize(1);
  timing_msg.layout.dim[0].label =
    "total_read_ms,pos_a_read_ms,pos_b_read_ms,vel_a_read_ms,vel_b_read_ms,"
    "read_math_ms,write_ms,state_publish_hz,error_count";
  timing_msg.layout.dim[0].size = 9;
  timing_msg.layout.dim[0].stride = 9;
  timing_msg.data = {
    last_read_ms_,
    last_pos_a_read_ms_,
    last_pos_b_read_ms_,
    last_vel_a_read_ms_,
    last_vel_b_read_ms_,
    last_read_math_ms_,
    last_write_ms_,
    measured_state_rate_hz_,
    static_cast<double>(error_count_),
  };
  read_timing_pub_->publish(timing_msg);

  auto cmd_status = std_msgs::msg::Float64MultiArray();
  cmd_status.layout.dim.resize(1);
  cmd_status.layout.dim[0].label =
    "bufs_free_a,bufs_free_b,min_bufs_free_a,min_bufs_free_b,velocity_writes,"
    "mv_full_errors,other_write_errors,last_error_code,control_rate_hz,parallel_motor_io,"
    "velocity_writes_skipped,move_in_progress,drive_stop_pending,deferred_move,"
    "mission_target_x,mission_target_y,mv_full_recoveries";
  cmd_status.layout.dim[0].size = 17;
  cmd_status.layout.dim[0].stride = 17;
  cmd_status.data = {
    static_cast<double>(last_bufs_a_),
    static_cast<double>(last_bufs_b_),
    static_cast<double>(min_bufs_a_ > 16 ? -1 : min_bufs_a_),
    static_cast<double>(min_bufs_b_ > 16 ? -1 : min_bufs_b_),
    static_cast<double>(velocity_writes_),
    static_cast<double>(mv_full_errors_),
    static_cast<double>(other_write_errors_),
    static_cast<double>(last_write_error_code_),
    control_rate_hz_,
    parallel_motor_io_ ? 1.0 : 0.0,
    static_cast<double>(velocity_writes_skipped_),
    move_in_progress_ ? 1.0 : 0.0,
    drive_stop_pending_ ? 1.0 : 0.0,
    deferred_move_ ? 1.0 : 0.0,
    deferred_move_ ? deferred_move_x_ : mission_target_x_,
    deferred_move_ ? deferred_move_y_ : mission_target_y_,
    static_cast<double>(mv_full_recoveries_),
  };
  motor_cmd_status_pub_->publish(cmd_status);
  min_bufs_a_ = 99;  // minimum since the last publish
  min_bufs_b_ = 99;

  // One synchronized diagnostic record for command transport, controller
  // application, motor-write completion, and encoder feedback.  ROS time is
  // used for cross-node timestamps; the controller's 100 Hz loop determines
  // the physical-response resolution.
  auto latency_msg = std_msgs::msg::Float64MultiArray();
  latency_msg.layout.dim.resize(1);
  latency_msg.layout.dim[0].label =
    "state_stamp_s,encoder_read_stamp_s,stream_seq_rx,stream_seq_applied,"
    "source_stamp_s,controller_rx_stamp_s,apply_begin_stamp_s,apply_done_stamp_s,"
    "received_vx_mm_s,received_vy_mm_s,applied_vx_mm_s,applied_vy_mm_s,"
    "cart_x_mm,cart_y_mm,selected_vx_mm_s,selected_vy_mm_s,"
    "motor_vx_mm_s,motor_vy_mm_s,position_vx_mm_s,position_vy_mm_s,"
    "motor_a_position_rad,motor_b_position_rad,motor_a_velocity_rad_s,"
    "motor_b_velocity_rad_s,read_time_ms,write_time_ms";
  latency_msg.layout.dim[0].size = 26;
  latency_msg.layout.dim[0].stride = 26;
  latency_msg.data = {
    rclcpp::Time(state_msg.header.stamp).seconds(),
    encoder_read_stamp_s_,
    static_cast<double>(traj_stream_seq_),
    static_cast<double>(traj_applied_seq_),
    traj_source_stamp_s_,
    traj_rx_stamp_s_,
    traj_apply_begin_stamp_s_,
    traj_apply_done_stamp_s_,
    traj_received_vx_mm_s_,
    traj_received_vy_mm_s_,
    traj_applied_vx_mm_s_,
    traj_applied_vy_mm_s_,
    1000.0 * cart_x_m_,
    1000.0 * cart_y_m_,
    1000.0 * cart_vx_ms_,
    1000.0 * cart_vy_ms_,
    1000.0 * cart_vx_measured_ms_,
    1000.0 * cart_vy_measured_ms_,
    1000.0 * cart_vx_from_position_ms_,
    1000.0 * cart_vy_from_position_ms_,
    motor_a_pos_rad_,
    motor_b_pos_rad_,
    motor_a_vel_rads_,
    motor_b_vel_rads_,
    last_read_ms_,
    last_write_ms_,
  };
  traj_latency_pub_->publish(latency_msg);

  // ── Joint states (for visualization / compatibility) ──
  auto js_msg = sensor_msgs::msg::JointState();
  js_msg.header.stamp = now();
  js_msg.name = {"motor_a_joint", "motor_b_joint"};
  js_msg.position = {motor_a_pos_rad_, motor_b_pos_rad_};
  js_msg.velocity = {motor_a_vel_rads_, motor_b_vel_rads_};
  joint_state_pub_->publish(js_msg);

  if (publish_odom_ || publish_odom_tf_) {
    publish_gantry_odometry(state_msg.header.stamp);
  }
}

void GantryController::reset_state_timer(double hz)
{
  hz = std::clamp(hz, 5.0, 120.0);
  stack_pose_publish_hz_ = hz;
  if (state_timer_) {
    state_timer_->cancel();
    state_timer_.reset();
  }
  const auto state_period = std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::duration<double>(1.0 / hz));
  state_timer_ = create_wall_timer(
    state_period, std::bind(&GantryController::publish_state, this));
}

void GantryController::publish_state_if_due()
{
  // Never slower than 20 Hz so dashboard cart pose stays live.
  const double hz = std::clamp(stack_pose_publish_hz_, 20.0, 120.0);
  const auto now = std::chrono::steady_clock::now();
  const double since = std::chrono::duration<double>(
    now - last_state_publish_time_).count();
  if (since < (1.0 / hz)) {
    return;
  }
  publish_state();
}

void GantryController::publish_home_sensors()
{
  if (!hardware_initialized_ || !node_a_ || !node_b_) {
    return;
  }
  // Published at 10 Hz in every mode (including during a homing seek) so the
  // raw home inputs can be watched live while diagnosing a failed approach.

  bool n0a, n0b, n1a, n1b;
  try {
    n0a = read_hub_input_raw(0, false);
    n0b = read_hub_input_raw(0, true);
    n1a = read_hub_input_raw(1, false);
    n1b = read_hub_input_raw(1, true);
  } catch (...) {
    return;
  }

  auto msg = std_msgs::msg::Float64MultiArray();
  msg.layout.dim.resize(1);
  msg.layout.dim[0].label =
    "node0_InA,node0_InB,node1_InA,node1_InB,"
    "back_active,left_active,"
    "back_node,back_input_b,back_active_high,"
    "left_node,left_input_b,left_active_high";
  msg.layout.dim[0].size = 12;
  msg.layout.dim[0].stride = 12;
  msg.data = {
    n0a ? 1.0 : 0.0, n0b ? 1.0 : 0.0, n1a ? 1.0 : 0.0, n1b ? 1.0 : 0.0,
    home_back_sensor_active() ? 1.0 : 0.0,
    home_left_sensor_active() ? 1.0 : 0.0,
    static_cast<double>(home_back_node_),
    home_back_input_b_ ? 1.0 : 0.0,
    home_back_input_active_high_ ? 1.0 : 0.0,
    static_cast<double>(home_left_node_),
    home_left_input_b_ ? 1.0 : 0.0,
    home_left_input_active_high_ ? 1.0 : 0.0,
  };
  home_sensors_pub_->publish(msg);
}

void GantryController::pose_sync_hz_callback(
  const std_msgs::msg::Float64::SharedPtr msg)
{
  if (!stack_pose_sync_adaptive_ || !msg) {
    return;
  }
  const double hz = std::clamp(msg->data, 5.0, 120.0);
  if (std::abs(hz - stack_pose_publish_hz_) < 0.5) {
    return;
  }
  stack_pose_publish_hz_ = hz;
  RCLCPP_INFO(get_logger(),
              "Following /stack/pose_sync_hz → /gantry/state target %.1f Hz", hz);
}

void GantryController::publish_gantry_odometry(const rclcpp::Time & stamp)
{
  const double x = cart_x_m_;
  const double y = cart_y_m_;
  const double vx = cart_vx_ms_;
  const double vy = cart_vy_ms_;

  if (publish_odom_) {
    nav_msgs::msg::Odometry odom;
    odom.header.stamp = stamp;
    odom.header.frame_id = odom_frame_id_;
    odom.child_frame_id = odom_child_frame_id_;

    odom.pose.pose.position.x = x;
    odom.pose.pose.position.y = y;
    odom.pose.pose.position.z = 0.0;
    odom.pose.pose.orientation.w = 1.0;

    odom.twist.twist.linear.x = vx;
    odom.twist.twist.linear.y = vy;
    odom.twist.twist.linear.z = 0.0;

    // Planar XY gantry: trust x/y; fix z/yaw
    std::fill(odom.pose.covariance.begin(), odom.pose.covariance.end(), 0.0);
    odom.pose.covariance[0] = 1e-4;
    odom.pose.covariance[7] = 1e-4;
    odom.pose.covariance[14] = 1e6;
    odom.pose.covariance[21] = 1e6;
    odom.pose.covariance[28] = 1e6;
    odom.pose.covariance[35] = 1e6;

    std::fill(odom.twist.covariance.begin(), odom.twist.covariance.end(), 0.0);
    odom.twist.covariance[0] = 1e-4;
    odom.twist.covariance[7] = 1e-4;
    odom.twist.covariance[35] = 1e6;

    odom_pub_->publish(odom);
  }

  if (publish_odom_tf_ && tf_broadcaster_) {
    geometry_msgs::msg::TransformStamped tf;
    tf.header.stamp = stamp;
    tf.header.frame_id = odom_frame_id_;
    tf.child_frame_id = odom_child_frame_id_;
    tf.transform.translation.x = x;
    tf.transform.translation.y = y;
    tf.transform.translation.z = 0.0;
    tf.transform.rotation.w = 1.0;
    tf_broadcaster_->sendTransform(tf);
  }
}

// ============================================================================
// JOYSTICK CALLBACK
// ============================================================================
void GantryController::joy_callback(const sensor_msgs::msg::Joy::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(state_mutex_);

  // Button 10: toggle between JOG and ZV_JOG
  if (msg->buttons.size() > 9) {
    static bool last_btn10 = false;
    if (msg->buttons[9] && !last_btn10) {
      if (current_mode_ == Mode::JOG) {
        current_mode_ = Mode::ZV_JOG;
        zv_state_ = ZvState::IDLE;
        zv_button_held_ = false;
        RCLCPP_INFO(get_logger(), "Switched to ZV_JOG mode");
      } else if (current_mode_ == Mode::ZV_JOG) {
        current_mode_ = Mode::JOG;
        RCLCPP_INFO(get_logger(), "Switched to JOG mode");
      }
    }
    last_btn10 = msg->buttons[9];
  }

  // ZV_JOG mode: same controls as JOG (LB + left stick)
  if (current_mode_ == Mode::ZV_JOG) {
    if (msg->axes.size() < 2 || msg->buttons.size() < 6) return;

    // RB = estop
    if (msg->buttons[5]) {
      zv_state_ = ZvState::IDLE;
      zv_button_held_ = false;
      emergency_stop();
      return;
    }

    bool lb_held = msg->buttons[4];

    // Apply deadzone to stick
    auto deadzone = [](double v, double dz) -> double {
      if (std::abs(v) < dz) return 0.0;
      return (v - std::copysign(dz, v)) / (1.0 - dz);
    };
    double lx = deadzone(joy_axis_sign_x_ * msg->axes[0], 0.08);
    double ly = deadzone(joy_axis_sign_y_ * msg->axes[1], 0.08);
    bool stick_active = lb_held && (std::abs(lx) > 0.01 || std::abs(ly) > 0.01);

    if (stick_active && !zv_button_held_) {
      // Stick just activated — start ZV ramp up
      zv_dir_x_ = (std::abs(lx) > std::abs(ly)) ? (lx > 0 ? 1.0 : -1.0) : 0.0;
      zv_dir_y_ = (std::abs(ly) >= std::abs(lx)) ? (ly > 0 ? 1.0 : -1.0) : 0.0;
      zv_state_ = ZvState::RAMP_UP_1;
      zv_transition_time_ = std::chrono::steady_clock::now();
      RCLCPP_INFO(get_logger(), "ZVD start: dir=(%.0f, %.0f)", zv_dir_x_, zv_dir_y_);
    }

    if (!stick_active && zv_button_held_) {
      // Stick just released — start ZVD ramp down
      if (zv_state_ == ZvState::FULL_SPEED || zv_state_ == ZvState::RAMP_UP_1 ||
          zv_state_ == ZvState::RAMP_UP_2)
      {
        zv_state_ = ZvState::RAMP_DOWN_1;
        zv_transition_time_ = std::chrono::steady_clock::now();
        RCLCPP_INFO(get_logger(), "ZVD stop: ramping down");
      }
    }

    zv_button_held_ = stick_active;
    last_cmd_time_ = std::chrono::steady_clock::now();
    return;
  }

  if (current_mode_ != Mode::JOG) return;
  if (msg->axes.size() < 2 || msg->buttons.size() < 6) { joy_enable_held_ = false; jog_vx_ = 0.0; jog_vy_ = 0.0; return; }

  // LB (button 4) = enable motion
  joy_enable_held_ = msg->buttons[4];

  // RB (button 5) = emergency stop
  if (msg->buttons[5]) {
    joy_enable_held_ = false;
    jog_vx_ = 0.0;
    jog_vy_ = 0.0;
    joy_enable_held_ = false;
    emergency_stop();
    return;
  }

  // D-pad or buttons to change speed preset
  // Y button (3) = cycle speed up, A button (0) = cycle speed down
  static bool last_y = false, last_a = false;
  if (msg->buttons[3] && !last_y) {
    jog_speed_preset_ = std::min(jog_speed_preset_ + 1, 2);
    RCLCPP_INFO(get_logger(), "Jog speed: %.0f mm/s", JOG_SPEEDS[jog_speed_preset_] * 1000);
  }
  if (msg->buttons[0] && !last_a) {
    jog_speed_preset_ = std::max(jog_speed_preset_ - 1, 0);
    RCLCPP_INFO(get_logger(), "Jog speed: %.0f mm/s", JOG_SPEEDS[jog_speed_preset_] * 1000);
  }
  last_y = msg->buttons[3];
  last_a = msg->buttons[0];

  if (joy_enable_held_) {
    double max_spd = JOG_SPEEDS[jog_speed_preset_];
    // Lab frame: origin bottom-left, +X right, +Y up (Logitech Dual Action)
    double lx = joy_axis_sign_x_ * msg->axes[0];
    double ly = joy_axis_sign_y_ * msg->axes[1];

    // Apply deadzone
    auto deadzone = [](double v, double dz) -> double {
      if (std::abs(v) < dz) return 0.0;
      return (v - std::copysign(dz, v)) / (1.0 - dz);
    };

    lx = deadzone(lx, 0.08);
    ly = deadzone(ly, 0.08);

    jog_vx_ = lx * max_spd;
    jog_vy_ = ly * max_spd;
    last_cmd_time_ = std::chrono::steady_clock::now();
  } else {
    jog_vx_ = 0.0;
    jog_vy_ = 0.0;
    joy_enable_held_ = false;
  }
}

// ============================================================================
// SERVICE CALLBACKS
// ============================================================================

void GantryController::set_mode_callback(
  const std::shared_ptr<gantry_control::srv::SetMode::Request> request,
  std::shared_ptr<gantry_control::srv::SetMode::Response> response)
{
  std::lock_guard<std::mutex> lock(state_mutex_);

  std::string mode_str = request->mode;

  // Stop current motion before switching
  invalidate_velocity_write_cache();
  if (motors_enabled_ && !estop_active_) {
    if (move_in_progress_ && current_mode_ == Mode::MISSION) {
      // A MISSION position move is still running in the drives. Anything sent
      // now would queue behind it in the 16-move buffer: the next mode's
      // velocity commands overflow it (MN_ERR_CMD_MV_FULL), and a follow-on
      // MoveTo makes MoveIsDone report the earlier move, so moves were
      // declared done mid-path. Stop it and hold commands until still.
      const std::string reason = "Mode change to " + mode_str + " during a MISSION move";
      begin_drive_stop(reason.c_str());
    } else if (!drive_stop_pending_) {
      send_velocity_synced(0.0, 0.0);
    }
    restore_motor_limits();
  }
  move_in_progress_ = false;
  deferred_move_ = false;

  // Any explicit mode change cancels an in-progress sensor homing so its state
  // flags do not linger (previously set_mode IDLE left homing_active_/status
  // stuck at "seek_left").
  if (homing_active_ && mode_str != "HOME") {
    homing_active_ = false;
    homing_phase_ = HomingPhase::Idle;
    homing_status_ = "aborted";
    pending_run_kind_ = PendingRunKind::None;
    reset_home_input_debounce();
    RCLCPP_WARN(get_logger(), "Sensor homing aborted by mode change to %s",
                mode_str.c_str());
  }

  if (mode_str == "IDLE") {
    current_mode_ = Mode::IDLE;
  } else if (mode_str == "HOME") {
    if (estop_active_) {
      response->success = false;
      response->message = "E-stop active. Clear E-stop first.";
      return;
    }
    if (homing_active_) {
      response->success = false;
      response->message = "Homing already in progress.";
      return;
    }
    if (!motors_enabled_) {
      if (!enable_motors()) {
        response->success = false;
        response->message = "Failed to enable motors for sensor homing.";
        return;
      }
    }
    begin_homing(PendingRunKind::ManualHome, Mode::IDLE);
    response->success = true;
    response->message = "Sensor homing started (seek back, then left).";
    RCLCPP_INFO(get_logger(), "Manual HOME — sensor homing");
    return;
  } else if (mode_str == "JOG") {
    if (!motors_enabled_) {
      response->success = false;
      response->message = "Motors not enabled.";
      return;
    }
    current_mode_ = Mode::JOG;
    jog_vx_ = 0.0;
    jog_vy_ = 0.0;
    joy_enable_held_ = false;
    jog_speed_preset_ = std::clamp<int>(request->jog_speed_preset, 0, 2);
    RCLCPP_INFO(get_logger(), "JOG mode, speed: %.0f mm/s",
                JOG_SPEEDS[jog_speed_preset_] * 1000);
  } else if (mode_str == "CSV") {
    if (!motors_enabled_) {
      response->success = false;
      response->message = "Motors not enabled.";
      return;
    }
    if (!load_csv_profile(request->csv_path)) {
      response->success = false;
      response->message = "Failed to load CSV: " + request->csv_path;
      return;
    }
    csv_index_ = 0;
    if (auto_home_before_run_ && !homed_) {
      begin_homing(PendingRunKind::Csv, Mode::CSV);
      RCLCPP_INFO(get_logger(),
                  "CSV loaded (%zu entries) — sensor homing before run",
                  csv_profile_.size());
    } else {
      current_mode_ = Mode::CSV;
      csv_start_time_ = std::chrono::steady_clock::now();
      RCLCPP_INFO(get_logger(), "CSV mode, loaded %zu entries from %s",
                  csv_profile_.size(), request->csv_path.c_str());
    }
  } else if (mode_str == "TRAJ") {
    clear_traj_profile();
    current_mode_ = Mode::TRAJ;
    traj_abort_ = false;
    move_in_progress_ = false;
    RCLCPP_INFO(get_logger(),
                "TRAJ mode — buffered WAYPOINTs or realtime STREAM on /traj_cmd; enable to start");
  } else if (mode_str == "MISSION") {
    if (!motors_enabled_) {
      response->success = false;
      response->message = "Motors not enabled.";
      return;
    }
    if (homing_active_) {
      response->success = false;
      response->message = "Homing in progress — wait before MISSION.";
      return;
    }
    if (auto_home_before_run_ && !homed_) {
      begin_homing(PendingRunKind::Mission, Mode::MISSION);
    } else {
      if (!homed_) {
        response->success = false;
        response->message = "Not homed. Call /gantry/set_mode with mode=HOME first.";
        return;
      }
      current_mode_ = Mode::MISSION;
    }
  } else if (mode_str == "ZV_JOG") {
    if (!motors_enabled_) {
      response->success = false;
      response->message = "Motors not enabled.";
      return;
    }
    current_mode_ = Mode::ZV_JOG;
    zv_state_ = ZvState::IDLE;
    zv_button_held_ = false;
    RCLCPP_INFO(
      get_logger(), "ZV_JOG mode (robust ZVD shaper). T=%.3fs zeta=%.3f. Hold LB + stick to move.",
      zv_T_, zv_zeta_);
  } else {
    response->success = false;
    response->message = "Unknown mode: " + mode_str;
    return;
  }

  response->success = true;
  response->message = "Mode set to " + mode_to_string(current_mode_);
  RCLCPP_INFO(get_logger(), "Mode → %s", mode_to_string(current_mode_).c_str());
}

void GantryController::move_to_callback(
  const std::shared_ptr<gantry_control::srv::MoveTo::Request> request,
  std::shared_ptr<gantry_control::srv::MoveTo::Response> response)
{
  std::lock_guard<std::mutex> lock(state_mutex_);

  if (current_mode_ != Mode::MISSION) {
    response->success = false;
    response->message = "Not in MISSION mode.";
    return;
  }

  if (homing_active_) {
    response->success = false;
    response->message = "Homing in progress.";
    return;
  }

  if (!homed_) {
    response->success = false;
    response->message = "Not homed.";
    return;
  }

  double tx = request->x;
  double ty = request->y;

  const double lim = workspace_limit_enable_ ? workspace_limit_m_ : WORKSPACE_M;
  if (tx < 0.0 || ty < 0.0 || tx > lim || ty > lim) {
    response->success = false;
    char buf[160];
    snprintf(
      buf, sizeof(buf),
      "Target (%.3f, %.3f) outside workspace [0, %.2f] m (cart at %.3f, %.3f)",
      tx, ty, lim, cart_x_m_, cart_y_m_);
    response->message = buf;
    RCLCPP_WARN(get_logger(), "%s", buf);
    return;
  }

  mission_target_x_ = tx;
  mission_target_y_ = ty;

  if (move_in_progress_ || drive_stop_pending_) {
    // Replace the running move: stop it, then start this one once the drives
    // are still (see drive_stop_wait_done).
    if (move_in_progress_ && !drive_stop_pending_) {
      begin_drive_stop("New MoveTo during a MISSION move");
    }
    deferred_move_ = true;
    deferred_move_x_ = tx;
    deferred_move_y_ = ty;
    move_in_progress_ = true;  // report not-done until the new move finishes
    response->success = true;
    char buf[128];
    snprintf(buf, sizeof(buf),
      "Moving to (%.3f, %.3f) m after the current move stops", tx, ty);
    response->message = buf;
    RCLCPP_INFO(get_logger(), "%s", buf);
    return;
  }

  constexpr double kAtTargetTolM = 0.008;
  if (std::hypot(cart_x_m_ - tx, cart_y_m_ - ty) <= kAtTargetTolM) {
    move_in_progress_ = false;
    response->success = true;
    char buf[128];
    snprintf(buf, sizeof(buf), "Already at (%.3f, %.3f) m", tx, ty);
    response->message = buf;
    RCLCPP_INFO(get_logger(), "%s", buf);
    return;
  }

  start_mission_move(tx, ty);

  response->success = true;
  char buf[128];
  snprintf(buf, sizeof(buf), "Moving to (%.3f, %.3f) m", tx, ty);
  response->message = buf;
  RCLCPP_INFO(get_logger(), "%s", buf);
}

void GantryController::start_mission_move(double tx, double ty)
{
  // Cart (m) → motor counts relative to home, then absolute encoder targets
  int32_t target_a, target_b;
  inverse_position(tx, ty, target_a, target_b);
  target_a += home_offset_a_;
  target_b += home_offset_b_;

  RCLCPP_INFO(
    get_logger(),
    "MoveTo cart=(%.3f, %.3f) m → motor counts A=%d B=%d (from cart 0,0)",
    tx, ty, target_a, target_b);

  {
    const double dx = tx - cart_x_m_;
    const double dy = ty - cart_y_m_;
    const double dist = std::hypot(dx, dy);
    double vx_lim = 0.0;
    double vy_lim = 0.0;
    if (dist > 1e-6) {
      vx_lim = mission_move_vel_ms_ * dx / dist;
      vy_lim = mission_move_vel_ms_ * dy / dist;
    } else {
      vx_lim = mission_move_vel_ms_;
    }
    apply_mission_move_limits(vx_lim, vy_lim);
  }

  send_position_synced(target_a, target_b);
  move_in_progress_ = true;
}

void GantryController::estop_callback(
  const std::shared_ptr<std_srvs::srv::Trigger::Request>,
  std::shared_ptr<std_srvs::srv::Trigger::Response> response)
{
  emergency_stop();
  response->success = true;
  response->message = "Emergency stop activated.";
}

void GantryController::clear_estop_callback(
  const std::shared_ptr<std_srvs::srv::Trigger::Request>,
  std::shared_ptr<std_srvs::srv::Trigger::Response> response)
{
  if (hardware_estop_enable_) {
    try {
      hardware_estop_input_active_ = hardware_estop_sensor_active();
    } catch (...) {
      hardware_estop_input_active_ = true;
      response->success = false;
      response->message =
        "Cannot clear E-stop: failed to read the physical E-stop input.";
      return;
    }
    if (hardware_estop_input_active_) {
      response->success = false;
      response->message =
        "Cannot clear E-stop while the physical switch is pressed/open.";
      return;
    }
  }
  clear_emergency_stop();
  payload_limit_tripped_ = false;
  workspace_limit_tripped_ = false;
  response->success = true;
  response->message = "Emergency stop cleared. Motors re-enabled.";
}

void GantryController::trip_payload_position_limit(
  const char * axis_label, double value_m)
{
  if (payload_limit_tripped_) {
    return;
  }
  payload_limit_tripped_ = true;
  RCLCPP_ERROR(
    get_logger(),
    "Payload vision limit exceeded: %s = %.1f mm (limit %.0f mm) — E-STOP",
    axis_label, value_m * 1000.0, payload_position_limit_m_ * 1000.0);
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    traj_abort_ = true;
    traj_running_ = false;
    clear_traj_profile();
    current_mode_ = Mode::IDLE;
  }
  emergency_stop();
}

void GantryController::payload_pose_callback(
  const std_msgs::msg::Float64MultiArray::SharedPtr msg)
{
  if (!payload_limit_monitor_enable_ || payload_limit_tripped_ || estop_active_) {
    return;
  }
  if (!motors_enabled_) {
    return;
  }
  if (msg->data.size() < 5) {
    return;
  }

  const double limit = payload_position_limit_m_;
  struct AxisSample { const char * name; double value; };
  const AxisSample axes[] = {
    {"x1", msg->data[1]},
    {"z1", msg->data[2]},
    {"x2", msg->data[3]},
    {"z2", msg->data[4]},
  };

  for (const auto & axis : axes) {
    if (!std::isfinite(axis.value)) {
      continue;
    }
    if (std::abs(axis.value) > limit) {
      trip_payload_position_limit(axis.name, axis.value);
      return;
    }
  }
}

void GantryController::enable_callback(
  const std::shared_ptr<std_srvs::srv::Trigger::Request>,
  std::shared_ptr<std_srvs::srv::Trigger::Response> response)
{
  if (estop_active_ || hardware_estop_input_active_) {
    response->success = false;
    response->message = hardware_estop_input_active_
      ? "Cannot enable: physical E-stop is pressed/open. Release it, then Clear E-stop."
      : "Cannot enable: E-stop is latched. Clear E-stop first.";
    return;
  }
  if (enable_motors()) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (current_mode_ == Mode::TRAJ && !traj_running_ && !homing_active_) {
      if (traj_profile_loaded_ && !traj_profile_.empty()) {
        start_traj_execution();
        response->success = true;
        response->message = homing_active_
          ? "Motors enabled. Homing before TRAJ playback..."
          : "Motors enabled. TRAJ buffered playback started.";
      } else if (traj_realtime_enable_) {
        start_traj_realtime();
        response->success = true;
        response->message = homing_active_
          ? "Motors enabled. Homing before TRAJ realtime..."
          : "Motors enabled. TRAJ realtime (STREAM) active.";
      } else {
        response->success = true;
        response->message = "Motors enabled. Load TRAJ profile via /traj_cmd first.";
      }
    } else {
      response->success = true;
      response->message = "Motors enabled.";
    }
  } else {
    response->success = false;
    response->message = "Failed to enable motors.";
  }
}

void GantryController::disable_callback(
  const std::shared_ptr<std_srvs::srv::Trigger::Request>,
  std::shared_ptr<std_srvs::srv::Trigger::Response> response)
{
  disable_motors();
  current_mode_ = Mode::IDLE;
  response->success = true;
  response->message = "Motors disabled.";
}

void GantryController::force_home_callback(
  const std::shared_ptr<std_srvs::srv::Trigger::Request>,
  std::shared_ptr<std_srvs::srv::Trigger::Response> response)
{
  if (homing_active_) {
    response->success = false;
    response->message = "Sensor homing in progress — wait for it to finish.";
    return;
  }
  if (move_in_progress_ ||
      current_mode_ == Mode::CSV ||
      current_mode_ == Mode::TRAJ ||
      current_mode_ == Mode::MISSION ||
      current_mode_ == Mode::ZV_JOG)
  {
    response->success = false;
    response->message =
      "Cannot force-home while a move is active. Stop (mode IDLE) first.";
    return;
  }

  if (!set_home_reference_here()) {
    response->success = false;
    response->message = "Failed to read motor encoders; home reference unchanged.";
    return;
  }

  if (motors_enabled_ && !estop_active_) {
    send_velocity_synced(0.0, 0.0);
  }
  current_mode_ = Mode::IDLE;

  RCLCPP_WARN(get_logger(),
              "FORCE HOME: current position set as software home (no seek). "
              "Offsets A=%d B=%d bias (%.3f, %.3f) m → cart (0, 0)",
              home_offset_a_, home_offset_b_,
              homing_cart_bias_x_, homing_cart_bias_y_);

  char buf[192];
  snprintf(
    buf, sizeof(buf),
    "Home forced at current position (no seek). cart -> (0, 0). "
    "Offsets A=%d B=%d.%s",
    home_offset_a_, home_offset_b_,
    estop_active_ ? " NOTE: E-stop still active - clear it before moving." : "");
  response->success = true;
  response->message = buf;
}

// ============================================================================
// MODE EXECUTORS
// ============================================================================

void GantryController::execute_idle()
{
  // Nothing to do — motors hold position via servo
}

bool GantryController::check_motor_homing_valid()
{
  if (!hardware_initialized_ || !node_a_ || !node_b_) {
    return false;
  }
  try {
    return node_a_->Motion.Homing.HomingValid() &&
           node_b_->Motion.Homing.HomingValid();
  } catch (...) {
    return false;
  }
}

void GantryController::begin_homing(PendingRunKind pending, Mode resume_mode)
{
  pending_run_kind_ = pending;
  mode_before_homing_ = resume_mode;
  homing_phase_ = HomingPhase::Validate;
  homing_active_ = true;
  homing_a_active_seen_ = false;
  homing_b_active_seen_ = false;
  reset_home_input_debounce();
  homing_status_ = "validate";
  homed_ = false;
  homing_cart_bias_x_ = 0.0;
  homing_cart_bias_y_ = 0.0;
  homing_deadline_ = std::chrono::steady_clock::now() +
    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
    std::chrono::duration<double>(homing_timeout_s_));
  current_mode_ = Mode::HOMING;
  RCLCPP_INFO(get_logger(), "Sensor homing started (resume mode %s)",
              mode_to_string(resume_mode).c_str());
}

void GantryController::fail_homing(const std::string & reason)
{
  RCLCPP_ERROR(get_logger(), "Sensor homing failed: %s", reason.c_str());
  homing_status_ = "failed";
  homing_phase_ = HomingPhase::Failed;
  homing_active_ = false;
  homed_ = false;
  homing_cart_bias_x_ = 0.0;
  homing_cart_bias_y_ = 0.0;
  pending_run_kind_ = PendingRunKind::None;
  try {
    send_velocity_synced(0.0, 0.0);
  } catch (...) {}
  current_mode_ = Mode::IDLE;
  homing_phase_ = HomingPhase::Idle;
  error_count_++;
}

bool GantryController::set_home_reference_here()
{
  try {
    home_offset_a_ = static_cast<int32_t>(node_a_->Motion.PosnMeasured.Value());
    home_offset_b_ = static_cast<int32_t>(node_b_->Motion.PosnMeasured.Value());

    // Motor angles are zero at the freshly captured offsets; compute the FK
    // bias so the reported cart pose reads (0, 0) at this position even though
    // the physical FK origin is rarely exactly (0, 0).
    motor_a_pos_rad_ = 0.0;
    motor_b_pos_rad_ = 0.0;
    forward_cartesian_unbiased(homing_cart_bias_x_, homing_cart_bias_y_);
  } catch (...) {
    return false;
  }

  homed_ = true;
  homing_status_ = "done";
  homing_phase_ = HomingPhase::Idle;

  cart_x_m_ = 0.0;
  cart_y_m_ = 0.0;
  cart_vx_ms_ = 0.0;
  cart_vy_ms_ = 0.0;
  cart_vx_measured_ms_ = 0.0;
  cart_vy_measured_ms_ = 0.0;
  cart_vx_from_position_ms_ = 0.0;
  cart_vy_from_position_ms_ = 0.0;
  position_velocity_initialized_ = false;
  workspace_limit_tripped_ = false;
  return true;
}

void GantryController::finalize_homing_success()
{
  if (!set_home_reference_here()) {
    fail_homing("encoder read after homing");
    return;
  }

  homing_active_ = false;
  current_mode_ = mode_before_homing_;

  // Homing seek can trip workspace E-stop before bias is applied; safe to clear at home.
  if (estop_active_) {
    clear_emergency_stop();
  }

  RCLCPP_INFO(get_logger(),
              "Sensor homing complete. Offsets A=%d B=%d software home (bias %.3f, %.3f) m → cart (0, 0)",
              home_offset_a_, home_offset_b_, homing_cart_bias_x_, homing_cart_bias_y_);

  dispatch_pending_run();
}

void GantryController::dispatch_pending_run()
{
  const auto kind = pending_run_kind_;
  pending_run_kind_ = PendingRunKind::None;

  switch (kind) {
    case PendingRunKind::TrajBuffered:
      do_start_traj_execution();
      break;
    case PendingRunKind::TrajRealtime:
      do_start_traj_realtime();
      break;
    case PendingRunKind::Csv:
      do_start_csv_run();
      break;
    case PendingRunKind::ManualHome:
    case PendingRunKind::Mission:
    case PendingRunKind::None:
    default:
      break;
  }
}

void GantryController::do_start_csv_run()
{
  csv_index_ = 0;
  csv_start_time_ = std::chrono::steady_clock::now();
  current_mode_ = Mode::CSV;
  RCLCPP_INFO(get_logger(), "CSV run started after homing");
}

void GantryController::reset_home_input_debounce()
{
  homing_left_debounce_count_ = 0;
  homing_back_debounce_count_ = 0;
}

bool GantryController::read_hub_input_raw(size_t node_index, bool input_b)
{
  sFnd::INode * node = nullptr;
  if (node_index == 0) {
    node = node_a_;
  } else if (node_index == 1) {
    node = node_b_;
  } else {
    return false;
  }
  node->Status.RT.Refresh();
  const auto & cpm = node->Status.RT.Value().cpm;
  return input_b ? (cpm.InB != 0) : (cpm.InA != 0);
}

bool GantryController::read_home_hub_input(
  size_t node_index, bool input_b, bool active_high)
{
  const bool raw = read_hub_input_raw(node_index, input_b);
  return active_high ? raw : !raw;
}

bool GantryController::home_left_sensor_active()
{
  return read_home_hub_input(
    home_left_node_, home_left_input_b_, home_left_input_active_high_);
}

bool GantryController::home_back_sensor_active()
{
  return read_home_hub_input(
    home_back_node_, home_back_input_b_, home_back_input_active_high_);
}

bool GantryController::hardware_estop_sensor_active()
{
  return read_home_hub_input(
    hardware_estop_node_, hardware_estop_input_b_, hardware_estop_active_high_);
}

void GantryController::monitor_hardware_estop(int pre_read)
{
  if (!hardware_estop_enable_) {
    hardware_estop_input_active_ = false;
    hardware_estop_debounce_count_ = 0;
    return;
  }

  bool active = true;  // Fail safe if the SC4 input cannot be read.
  if (pre_read >= 0) {
    active = pre_read != 0;
  } else {
    try {
      active = hardware_estop_sensor_active();
    } catch (...) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "Physical E-stop input read failed; treating it as active");
    }
  }

  const bool was_active = hardware_estop_input_active_;
  hardware_estop_input_active_ = active;
  if (active) {
    hardware_estop_debounce_count_ = std::min(
      hardware_estop_debounce_count_ + 1, hardware_estop_debounce_ticks_ + 1);
    if (hardware_estop_debounce_count_ >= hardware_estop_debounce_ticks_ &&
        !estop_active_)
    {
      RCLCPP_ERROR(
        get_logger(),
        "PHYSICAL E-STOP ACTIVE on node%zu input%c; stopping both axes now",
        hardware_estop_node_, hardware_estop_input_b_ ? 'B' : 'A');
      emergency_stop();
    }
    return;
  }

  hardware_estop_debounce_count_ = 0;
  if (was_active && estop_active_) {
    RCLCPP_WARN(
      get_logger(),
      "Physical E-stop released; stop remains latched until explicit Clear E-stop");
  }
}

bool GantryController::home_sensors_both_active_debounced()
{
  if (home_left_sensor_active()) {
    homing_left_debounce_count_ =
      std::min(homing_left_debounce_count_ + 1, homing_input_debounce_ticks_ + 1);
  } else {
    homing_left_debounce_count_ = 0;
  }
  if (home_back_sensor_active()) {
    homing_back_debounce_count_ =
      std::min(homing_back_debounce_count_ + 1, homing_input_debounce_ticks_ + 1);
  } else {
    homing_back_debounce_count_ = 0;
  }
  return homing_left_debounce_count_ >= homing_input_debounce_ticks_ &&
         homing_back_debounce_count_ >= homing_input_debounce_ticks_;
}

void GantryController::execute_homing()
{
  if (!hardware_initialized_ || !node_a_ || !node_b_) {
    fail_homing("hardware not ready");
    return;
  }

  const auto now = std::chrono::steady_clock::now();
  if (now > homing_deadline_) {
    fail_homing("timeout");
    return;
  }

  if (homing_mode_ == HomingMode::SensorInputs) {
    execute_homing_sensor_inputs();
    return;
  }
  execute_homing_teknic();
}

void GantryController::execute_homing_sensor_inputs()
{
  const double seek_speed = std::clamp(0.5 * mission_move_vel_ms_, 0.005, MAX_VEL_MS);
  // Magnitude comes from mission_move_vel_ms; direction comes from the sign of
  // homing_seek_vx_ms / homing_seek_vy_ms so a mis-placed home switch can be
  // reached by flipping the param sign (no rebuild).
  const double vx_dir = (homing_seek_vx_ms_ >= 0.0) ? 1.0 : -1.0;
  const double vy_dir = (homing_seek_vy_ms_ >= 0.0) ? 1.0 : -1.0;
  const double vx_seek = vx_dir * seek_speed;  // left / X approach
  const double vy_seek = vy_dir * seek_speed;  // back / Y approach

  try {
    switch (homing_phase_) {
      case HomingPhase::Validate:
        homing_status_ = "validate";
        homing_phase_ = HomingPhase::SensorCheck;
        break;

      case HomingPhase::SensorCheck:
        homing_status_ = "sensor_check";
        if (home_sensors_both_active_debounced()) {
          send_cartesian_velocity(0.0, 0.0);
          reset_home_input_debounce();
          RCLCPP_INFO(
            get_logger(),
            "Homing: both home sensors already active; releasing +X/+Y before re-approach");
          homing_phase_ = HomingPhase::ReleaseHomeSwitches;
          break;
        }
        reset_home_input_debounce();
        // Always seek back first (do not skip to left if back input reads idle/noisy).
        RCLCPP_INFO(get_logger(),
                    "Homing: seek back first (node %zu input %c), then left (node %zu input %c)",
                    home_back_node_, home_back_input_b_ ? 'B' : 'A',
                    home_left_node_, home_left_input_b_ ? 'B' : 'A');
        homing_phase_ = HomingPhase::SeekBack;
        break;

      case HomingPhase::ReleaseHomeSwitches:
        homing_status_ = "release_home";
        if (!(home_left_sensor_active() && home_back_sensor_active())) {
          send_cartesian_velocity(0.0, 0.0);
          reset_home_input_debounce();
          RCLCPP_INFO(
            get_logger(),
            "Homing: home switch released; seeking back then left");
          homing_phase_ = HomingPhase::SeekBack;
          break;
        }
        // Move gently into the workspace so already-active switches deassert,
        // then run the normal back→left approach to establish a fresh home edge.
        send_cartesian_velocity(seek_speed, seek_speed);
        break;

      case HomingPhase::SeekBack:
        homing_status_ = "seek_back";
        if (home_sensors_both_active_debounced()) {
          send_cartesian_velocity(0.0, 0.0);
          homing_phase_ = HomingPhase::Finalize;
          break;
        }
        {
          if (home_back_sensor_active()) {
            homing_back_debounce_count_ =
              std::min(homing_back_debounce_count_ + 1, homing_input_debounce_ticks_ + 1);
          } else {
            homing_back_debounce_count_ = 0;
          }
          if (homing_back_debounce_count_ >= homing_input_debounce_ticks_) {
            send_cartesian_velocity(0.0, 0.0);
            RCLCPP_INFO(get_logger(), "Back sensor active.");
            homing_left_debounce_count_ = 0;
            if (home_left_sensor_active()) {
              homing_phase_ = HomingPhase::Finalize;
            } else {
              homing_phase_ = HomingPhase::SeekLeft;
            }
            break;
          }
        }
        RCLCPP_INFO_THROTTLE(
          get_logger(), *get_clock(), 1000,
          "seek_back: driving Y @ %.3f m/s | back_raw(n%zu%c)=%d back_active=%d "
          "left_raw(n%zu%c)=%d left_active=%d | cart x=%.3f y=%.3f",
          vy_seek, home_back_node_, home_back_input_b_ ? 'B' : 'A',
          read_hub_input_raw(home_back_node_, home_back_input_b_) ? 1 : 0,
          home_back_sensor_active() ? 1 : 0,
          home_left_node_, home_left_input_b_ ? 'B' : 'A',
          read_hub_input_raw(home_left_node_, home_left_input_b_) ? 1 : 0,
          home_left_sensor_active() ? 1 : 0,
          cart_x_m_, cart_y_m_);
        // Lab frame: origin bottom-left, +Y up → back = negative Y only (no X during back seek).
        send_cartesian_velocity(0.0, vy_seek);
        break;

      case HomingPhase::SeekLeft:
        homing_status_ = "seek_left";
        if (home_sensors_both_active_debounced()) {
          send_cartesian_velocity(0.0, 0.0);
          homing_phase_ = HomingPhase::Finalize;
          break;
        }
        {
          if (home_left_sensor_active()) {
            homing_left_debounce_count_ =
              std::min(homing_left_debounce_count_ + 1, homing_input_debounce_ticks_ + 1);
          } else {
            homing_left_debounce_count_ = 0;
          }
          if (homing_left_debounce_count_ >= homing_input_debounce_ticks_) {
            send_cartesian_velocity(0.0, 0.0);
            if (home_back_sensor_active()) {
              RCLCPP_INFO(get_logger(), "Left sensor active — both home inputs on.");
              reset_home_input_debounce();
              homing_phase_ = HomingPhase::Finalize;
            } else {
              fail_homing("left sensor reached but back sensor not active");
            }
            break;
          }
        }
        RCLCPP_INFO_THROTTLE(
          get_logger(), *get_clock(), 1000,
          "seek_left: driving X @ %.3f m/s | left_raw(n%zu%c)=%d left_active=%d "
          "back_raw(n%zu%c)=%d back_active=%d | cart x=%.3f y=%.3f",
          vx_seek, home_left_node_, home_left_input_b_ ? 'B' : 'A',
          read_hub_input_raw(home_left_node_, home_left_input_b_) ? 1 : 0,
          home_left_sensor_active() ? 1 : 0,
          home_back_node_, home_back_input_b_ ? 'B' : 'A',
          read_hub_input_raw(home_back_node_, home_back_input_b_) ? 1 : 0,
          home_back_sensor_active() ? 1 : 0,
          cart_x_m_, cart_y_m_);
        send_cartesian_velocity(vx_seek, 0.0);
        break;

      case HomingPhase::Finalize:
        send_cartesian_velocity(0.0, 0.0);
        if (!home_sensors_both_active_debounced()) {
          homing_status_ = "finalize_wait";
          break;
        }
        finalize_homing_success();
        break;

      case HomingPhase::Failed:
      case HomingPhase::Idle:
      default:
        send_cartesian_velocity(0.0, 0.0);
        break;
    }
  } catch (const std::exception & e) {
    fail_homing(e.what());
  } catch (...) {
    fail_homing("unknown exception during sensor homing");
  }
}

void GantryController::execute_homing_teknic()
{
  try {
    switch (homing_phase_) {
      case HomingPhase::Validate:
        homing_status_ = "validate";
        if (!check_motor_homing_valid()) {
          fail_homing(
            "HomingValid false — configure HOME_TO_SWITCH homing in Teknic ClearView for both motors");
          return;
        }
        homing_phase_ = HomingPhase::StartA;
        break;

      case HomingPhase::StartA:
        homing_status_ = "motor_a";
        RCLCPP_INFO(get_logger(), "Homing motor A (node 0)...");
        node_a_->Motion.Homing.SignalInvalid();
        invalidate_velocity_write_cache();
        node_a_->Motion.Homing.Initiate();
        homing_a_active_seen_ = false;
        homing_phase_ = HomingPhase::WaitA;
        break;

      case HomingPhase::WaitA: {
        homing_status_ = "motor_a";
        if (node_a_->Motion.Homing.IsHoming()) {
          homing_a_active_seen_ = true;
          return;
        }
        if (!homing_a_active_seen_) {
          return;
        }
        if (!node_a_->Motion.Homing.WasHomed()) {
          fail_homing("motor A did not home (check switch / ClearView direction)");
          return;
        }
        RCLCPP_INFO(get_logger(), "Motor A homed.");
        homing_phase_ = homing_sequential_ ? HomingPhase::StartB : HomingPhase::Finalize;
        break;
      }

      case HomingPhase::StartB:
        homing_status_ = "motor_b";
        RCLCPP_INFO(get_logger(), "Homing motor B (node 1)...");
        node_b_->Motion.Homing.SignalInvalid();
        invalidate_velocity_write_cache();
        node_b_->Motion.Homing.Initiate();
        homing_b_active_seen_ = false;
        homing_phase_ = HomingPhase::WaitB;
        break;

      case HomingPhase::WaitB: {
        homing_status_ = "motor_b";
        if (node_b_->Motion.Homing.IsHoming()) {
          homing_b_active_seen_ = true;
          return;
        }
        if (!homing_b_active_seen_) {
          return;
        }
        if (!node_b_->Motion.Homing.WasHomed()) {
          fail_homing("motor B did not home (check switch / ClearView direction)");
          return;
        }
        RCLCPP_INFO(get_logger(), "Motor B homed.");
        homing_phase_ = HomingPhase::Finalize;
        break;
      }

      case HomingPhase::Finalize:
        finalize_homing_success();
        break;

      case HomingPhase::Failed:
      case HomingPhase::Idle:
      case HomingPhase::SensorCheck:
      case HomingPhase::SeekBack:
      case HomingPhase::SeekLeft:
      default:
        break;
    }
  } catch (const std::exception & e) {
    fail_homing(e.what());
  } catch (...) {
    fail_homing("unknown exception during teknic homing");
  }
}

void GantryController::execute_jog()
{
  // Watchdog: if no joystick input for timeout, stop
  auto elapsed = std::chrono::steady_clock::now() - last_cmd_time_;
  double elapsed_s = std::chrono::duration<double>(elapsed).count();

  double vx = jog_vx_;
  double vy = jog_vy_;

  if (elapsed_s > WATCHDOG_TIMEOUT_S) {
    vx = 0.0;
    vy = 0.0;
  }

  // CoreXY inverse kinematics → motor RPM
  send_cartesian_velocity(vx, vy);
}

void GantryController::execute_zv_jog()
{
  // Update parameters dynamically (adaptive sway-ID nodes can push zv_T live)
  zv_T_ = get_parameter("zv_T").as_double();
  zv_zeta_ = get_parameter("zv_zeta").as_double();

  // Robust ZVD (Zero-Vibration-Derivative) 3-impulse shaper. Unlike a plain
  // ZV shaper, ZVD also zeros the *derivative* of residual vibration with
  // respect to the payload's natural frequency, so it stays low-vibration
  // even if the real sway frequency drifts from the modeled one (e.g. rope
  // length / payload mass changes). zv_T_ is the impulse spacing, i.e. half
  // the damped oscillation period T = pi / omega_d.
  double zeta = std::clamp(zv_zeta_, 0.0, 0.99);
  double wd_factor = std::sqrt(std::max(1.0 - zeta * zeta, 1e-12));
  double K = std::exp(-M_PI * zeta / wd_factor);
  double denom = 1.0 + 2.0 * K + K * K;
  double A0 = 1.0 / denom;
  double A1 = 2.0 * K / denom;
  // A2 = K * K / denom is implicit: A0 + A1 + A2 == 1 once FULL_SPEED is reached.

  double gain = 0.0;

  switch (zv_state_) {
    case ZvState::IDLE:
      gain = 0.0;
      break;

    case ZvState::RAMP_UP_1: {
      // First impulse: A0 of full speed for T seconds
      gain = A0;
      auto elapsed = std::chrono::steady_clock::now() - zv_transition_time_;
      if (std::chrono::duration<double>(elapsed).count() >= zv_T_) {
        zv_state_ = ZvState::RAMP_UP_2;
        zv_transition_time_ = std::chrono::steady_clock::now();
      }
      break;
    }

    case ZvState::RAMP_UP_2: {
      // Second impulse: A0 + A1 of full speed for T seconds
      gain = A0 + A1;
      auto elapsed = std::chrono::steady_clock::now() - zv_transition_time_;
      if (std::chrono::duration<double>(elapsed).count() >= zv_T_) {
        zv_state_ = ZvState::FULL_SPEED;
        RCLCPP_INFO(get_logger(), "ZVD: full speed");
      }
      break;
    }

    case ZvState::FULL_SPEED:
      // Third impulse: full speed until button released
      gain = 1.0;
      break;

    case ZvState::RAMP_DOWN_1: {
      // Mirror of RAMP_UP_2: drop by A2 for T seconds
      gain = 1.0 - A0;
      auto elapsed = std::chrono::steady_clock::now() - zv_transition_time_;
      if (std::chrono::duration<double>(elapsed).count() >= zv_T_) {
        zv_state_ = ZvState::RAMP_DOWN_2;
        zv_transition_time_ = std::chrono::steady_clock::now();
      }
      break;
    }

    case ZvState::RAMP_DOWN_2: {
      // Mirror of RAMP_UP_1: drop by A1 for T seconds, then stop
      gain = 1.0 - A0 - A1;
      auto elapsed = std::chrono::steady_clock::now() - zv_transition_time_;
      if (std::chrono::duration<double>(elapsed).count() >= zv_T_) {
        zv_state_ = ZvState::IDLE;
        gain = 0.0;
        RCLCPP_INFO(get_logger(), "ZVD: stopped");
      }
      break;
    }
  }

  double vx = zv_dir_x_ * gain * JOG_SPEEDS[jog_speed_preset_];
  double vy = zv_dir_y_ * gain * JOG_SPEEDS[jog_speed_preset_];
  send_cartesian_velocity(vx, vy);
}

void GantryController::execute_csv()
{
  if (homing_active_) {
    return;
  }

  auto elapsed = std::chrono::steady_clock::now() - csv_start_time_;
  double t = std::chrono::duration<double>(elapsed).count();

  // Find current CSV entry
  while (csv_index_ < csv_profile_.size() - 1 &&
         csv_profile_[csv_index_ + 1].time_s <= t) {
    csv_index_++;
  }

  // The last row marks the end of the profile. Previously playback held the
  // last row's velocity forever and never left CSV mode.
  if (csv_profile_.empty() || t >= csv_profile_.back().time_s) {
    send_velocity_synced(0.0, 0.0);
    current_mode_ = Mode::IDLE;
    RCLCPP_INFO(get_logger(), "CSV profile complete (%.3f s) → IDLE", t);
    return;
  }

  // Step input: use the velocity from the current entry directly (no interpolation)
  double vx_ms = csv_profile_[csv_index_].vx_mm_s / 1000.0;
  double vy_ms = csv_profile_[csv_index_].vy_mm_s / 1000.0;

  RCLCPP_DEBUG(get_logger(), "CSV t=%.3f vx=%.1f vy=%.1f", t, vx_ms * 1000, vy_ms * 1000);
  send_cartesian_velocity(vx_ms, vy_ms);
}

void GantryController::clear_traj_profile()
{
  timed_profile_armed_ = false;
  precise_profile_timing_ = false;
  traj_profile_.clear();
  traj_index_ = 0;
  traj_profile_loaded_ = false;
  traj_running_ = false;
  traj_realtime_active_ = false;
  stream_vx_mm_s_ = 0.0;
  stream_vy_mm_s_ = 0.0;
  reset_traj_write_cache();
}

void GantryController::execute_timed_profile_callback(
  const std::shared_ptr<gantry_control::srv::ExecuteTimedProfile::Request> request,
  std::shared_ptr<gantry_control::srv::ExecuteTimedProfile::Response> response)
{
  std::lock_guard<std::mutex> lock(state_mutex_);
  response->accepted_start_time = request->start_time;

  if (current_mode_ != Mode::TRAJ || !motors_enabled_ || !homed_ || estop_active_ ||
      hardware_estop_input_active_ || homing_active_)
  {
    response->success = false;
    response->message =
      "Timed profile requires enabled, homed, non-E-stopped TRAJ mode";
    return;
  }

  const size_t count = request->time_s.size();
  if (count < 2 || count > 16 || request->vx_mm_s.size() != count ||
      request->vy_mm_s.size() != count)
  {
    response->success = false;
    response->message = "Timed profile arrays must have equal length in [2, 16]";
    return;
  }
  if (std::abs(request->time_s.front()) > 1.0e-9) {
    response->success = false;
    response->message = "Timed profile must begin at time_s=0";
    return;
  }
  for (size_t index = 0; index < count; ++index) {
    const double t = request->time_s[index];
    const double vx = request->vx_mm_s[index];
    const double vy = request->vy_mm_s[index];
    if (!std::isfinite(t) || !std::isfinite(vx) || !std::isfinite(vy) ||
        t < 0.0 || std::abs(vx) > 1000.0 * MAX_VEL_MS ||
        std::abs(vy) > 1000.0 * MAX_VEL_MS ||
        (index > 0 && t <= request->time_s[index - 1]))
    {
      response->success = false;
      response->message = "Timed profile has invalid time ordering or velocity";
      return;
    }
  }
  if (request->time_s.back() > 60.0 ||
      std::abs(request->vx_mm_s.back()) > 1.0e-9 ||
      std::abs(request->vy_mm_s.back()) > 1.0e-9)
  {
    response->success = false;
    response->message = "Timed profile must end at zero velocity within 60 seconds";
    return;
  }

  const double requested_start_s =
    static_cast<double>(request->start_time.sec) +
    1.0e-9 * static_cast<double>(request->start_time.nanosec);
  const double lead_s = requested_start_s - now().seconds();
  if (!std::isfinite(lead_s) || lead_s < 0.10 || lead_s > 5.0) {
    response->success = false;
    response->message = "Timed profile start must be 0.10 to 5.0 seconds in the future";
    return;
  }

  traj_profile_.clear();
  traj_profile_.reserve(count);
  for (size_t index = 0; index < count; ++index) {
    traj_profile_.push_back(CsvEntry{
      request->time_s[index], request->vx_mm_s[index], request->vy_mm_s[index]});
  }
  traj_index_ = 0;
  traj_profile_loaded_ = true;
  traj_abort_ = false;
  timed_profile_start_time_ =
    std::chrono::steady_clock::now() + std::chrono::duration_cast<
      std::chrono::steady_clock::duration>(std::chrono::duration<double>(lead_s));
  timed_profile_start_ros_s_ = requested_start_s;
  timed_profile_armed_ = true;
  precise_profile_timing_ = true;
  traj_running_ = true;
  traj_realtime_active_ = true;
  stream_vx_mm_s_ = 0.0;
  stream_vy_mm_s_ = 0.0;
  last_cmd_time_ = std::chrono::steady_clock::now();
  send_traj_cartesian_velocity(0.0, 0.0, true);

  response->success = true;
  response->message =
    "Controller-timed profile armed for absolute start time";
  RCLCPP_INFO(
    get_logger(),
    "Controller-timed TRAJ armed: lead=%.3fs knots=%zu duration=%.6fs",
    lead_s, count, request->time_s.back());
}

void GantryController::publish_motion_start()
{
  gantry_control::msg::TrajCmd msg;
  msg.header.stamp = now();
  msg.command = gantry_control::msg::TrajCmd::MOTION_START;
  msg.time_s = 0.0;
  traj_cmd_pub_->publish(msg);
}

void GantryController::publish_traj_playback(double profile_time_s)
{
  if (traj_profile_.empty() || traj_index_ >= traj_profile_.size()) {
    return;
  }

  const auto & seg = traj_profile_[traj_index_];
  gantry_control::msg::TrajCmd msg;
  msg.header.stamp = now();
  msg.command = gantry_control::msg::TrajCmd::PLAYBACK;
  msg.time_s = profile_time_s;
  msg.x = cart_x_m_;
  msg.y = cart_y_m_;
  msg.vx_mm_s = seg.vx_mm_s;
  msg.vy_mm_s = seg.vy_mm_s;
  msg.motor_a_pos_rad = motor_a_pos_rad_;
  msg.motor_b_pos_rad = motor_b_pos_rad_;
  msg.motor_a_vel_rad_s = motor_a_vel_rads_;
  msg.motor_b_vel_rad_s = motor_b_vel_rads_;
  traj_cmd_pub_->publish(msg);
}

void GantryController::do_start_traj_execution()
{
  traj_realtime_active_ = false;
  traj_index_ = 0;
  traj_start_time_ = std::chrono::steady_clock::now();
  traj_running_ = true;
  reset_traj_write_cache();
  publish_motion_start();
  RCLCPP_INFO(get_logger(),
              "TRAJ buffered playback started (%zu segments) — profile time t=0",
              traj_profile_.size());
}

void GantryController::do_start_traj_realtime(bool reset_stream_command)
{
  traj_realtime_active_ = true;
  traj_index_ = 0;
  traj_start_time_ = std::chrono::steady_clock::now();
  traj_running_ = true;
  if (reset_stream_command) {
    stream_vx_mm_s_ = 0.0;
    stream_vy_mm_s_ = 0.0;
  }
  last_cmd_time_ = std::chrono::steady_clock::now();
  reset_traj_write_cache();
  publish_motion_start();
  RCLCPP_INFO(get_logger(),
              "TRAJ realtime started — publish STREAM on /traj_cmd (vx_mm_s, vy_mm_s)");
}

void GantryController::start_traj_execution()
{
  if (traj_profile_.empty()) {
    RCLCPP_WARN(get_logger(), "TRAJ profile empty — cannot start playback");
    return;
  }
  if (homing_active_) {
    RCLCPP_WARN(get_logger(), "Homing in progress — TRAJ start deferred");
    return;
  }
  if (auto_home_before_run_ && !homed_) {
    begin_homing(PendingRunKind::TrajBuffered, Mode::TRAJ);
    return;
  }
  do_start_traj_execution();
}

void GantryController::start_traj_realtime(bool reset_stream_command)
{
  if (homing_active_) {
    RCLCPP_WARN(get_logger(), "Homing in progress — TRAJ realtime deferred");
    return;
  }
  if (auto_home_before_run_ && !homed_) {
    begin_homing(PendingRunKind::TrajRealtime, Mode::TRAJ);
    return;
  }
  do_start_traj_realtime(reset_stream_command);
}

void GantryController::publish_traj_playback_realtime(
  double profile_time_s, double vx_mm_s, double vy_mm_s)
{
  gantry_control::msg::TrajCmd msg;
  msg.header.stamp = now();
  msg.command = gantry_control::msg::TrajCmd::PLAYBACK;
  msg.time_s = profile_time_s;
  msg.x = cart_x_m_;
  msg.y = cart_y_m_;
  msg.vx_mm_s = vx_mm_s;
  msg.vy_mm_s = vy_mm_s;
  msg.motor_a_pos_rad = motor_a_pos_rad_;
  msg.motor_b_pos_rad = motor_b_pos_rad_;
  msg.motor_a_vel_rad_s = motor_a_vel_rads_;
  msg.motor_b_vel_rad_s = motor_b_vel_rads_;
  traj_cmd_pub_->publish(msg);
}

void GantryController::traj_cmd_callback(
  const gantry_control::msg::TrajCmd::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(state_mutex_);

  if (current_mode_ != Mode::TRAJ) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 2000,
      "Ignoring /traj_cmd — not in TRAJ mode");
    return;
  }

  last_cmd_time_ = std::chrono::steady_clock::now();

  if (msg->command == gantry_control::msg::TrajCmd::ABORT) {
    traj_abort_ = true;
    traj_running_ = false;
    clear_traj_profile();
    send_velocity_synced(0.0, 0.0);
    current_mode_ = Mode::IDLE;
    RCLCPP_WARN(get_logger(), "TRAJ abort → IDLE");
    return;
  }

  if (msg->command == gantry_control::msg::TrajCmd::MOTION_START ||
      msg->command == gantry_control::msg::TrajCmd::PLAYBACK) {
    return;
  }

  if (msg->command == gantry_control::msg::TrajCmd::PROFILE_START) {
    clear_traj_profile();
    traj_realtime_active_ = false;
    RCLCPP_INFO(get_logger(), "TRAJ profile load started");
    return;
  }

  if (msg->command == gantry_control::msg::TrajCmd::PROFILE_DONE) {
    traj_profile_loaded_ = true;
    traj_realtime_active_ = false;
    RCLCPP_INFO(get_logger(), "TRAJ profile loaded (%zu segments)",
                traj_profile_.size());
    RCLCPP_INFO(get_logger(),
                "Profile times are relative to motion start — call /gantry/enable");
    return;
  }

  if (msg->command == gantry_control::msg::TrajCmd::STREAM) {
    const bool changed =
      !traj_received_velocity_valid_ ||
      std::abs(msg->vx_mm_s - traj_received_vx_mm_s_) > 1.0e-9 ||
      std::abs(msg->vy_mm_s - traj_received_vy_mm_s_) > 1.0e-9;
    if (changed) {
      traj_stream_seq_++;
      traj_source_stamp_s_ =
        static_cast<double>(msg->header.stamp.sec) +
        1.0e-9 * static_cast<double>(msg->header.stamp.nanosec);
      traj_rx_stamp_s_ = now().seconds();
      traj_received_vx_mm_s_ = msg->vx_mm_s;
      traj_received_vy_mm_s_ = msg->vy_mm_s;
      traj_received_velocity_valid_ = true;
    }
    stream_vx_mm_s_ = msg->vx_mm_s;
    stream_vy_mm_s_ = msg->vy_mm_s;
    last_cmd_time_ = std::chrono::steady_clock::now();
    if (!traj_running_ && motors_enabled_ && traj_realtime_enable_) {
      start_traj_realtime(false);
    }
    return;
  }

  if (msg->command == gantry_control::msg::TrajCmd::WAYPOINT) {
    CsvEntry entry;
    entry.time_s = msg->time_s;
    entry.vx_mm_s = msg->vx_mm_s;
    entry.vy_mm_s = msg->vy_mm_s;
    traj_profile_.push_back(entry);
    RCLCPP_INFO(get_logger(),
                "TRAJ segment[%zu] t=%.3fs v=(%.1f, %.1f) mm/s pos=(%.3f, %.3f) m",
                traj_profile_.size(), entry.time_s,
                entry.vx_mm_s, entry.vy_mm_s, msg->x, msg->y);
    return;
  }

  RCLCPP_WARN(get_logger(), "Unknown /traj_cmd command: %u", msg->command);
}

void GantryController::execute_traj()
{
  if (traj_abort_) {
    send_velocity_synced(0.0, 0.0);
    reset_traj_write_cache();
    traj_running_ = false;
    traj_abort_ = false;
    clear_traj_profile();
    current_mode_ = Mode::IDLE;
    RCLCPP_WARN(get_logger(), "TRAJ aborted → IDLE");
    return;
  }

  if (!motors_enabled_) {
    return;
  }

  if (!traj_running_) {
    return;
  }

  // A timed profile is loaded atomically while realtime STREAM is holding
  // zero.  Let the 100 Hz loop that arrives just before the requested epoch
  // wait the final fraction of a cycle, then own every subsequent switch on
  // this same steady clock.  The wait is capped near one normal control period
  // so physical E-stop polling is not delayed beyond its existing cadence.
  if (timed_profile_armed_) {
    auto steady_now = std::chrono::steady_clock::now();
    if (steady_now < timed_profile_start_time_) {
      const double remaining_s = std::chrono::duration<double>(
        timed_profile_start_time_ - steady_now).count();
      if (remaining_s <= 0.012) {
        std::this_thread::sleep_until(timed_profile_start_time_);
      } else {
        send_traj_cartesian_velocity(0.0, 0.0);
        return;
      }
    }
    timed_profile_armed_ = false;
    traj_realtime_active_ = false;
    traj_start_time_ = timed_profile_start_time_;
    traj_index_ = 0;
    reset_traj_write_cache();
    publish_motion_start();
    RCLCPP_INFO(
      get_logger(), "Controller-timed TRAJ started (%zu knots)",
      traj_profile_.size());
  }

  auto elapsed = std::chrono::steady_clock::now() - traj_start_time_;
  double t = std::chrono::duration<double>(elapsed).count();

  // ── Real-time STREAM (research nodes) ──
  if (traj_realtime_active_) {
    double cmd_age = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - last_cmd_time_).count();
    double vx_ms = 0.0;
    double vy_ms = 0.0;
    if (cmd_age <= traj_stream_timeout_s_) {
      vx_ms = stream_vx_mm_s_ / 1000.0;
      vy_ms = stream_vy_mm_s_ / 1000.0;
    }
    publish_traj_playback_realtime(t, stream_vx_mm_s_, stream_vy_mm_s_);
    const bool new_stream_command = traj_stream_seq_ != traj_applied_seq_;
    if (new_stream_command) {
      traj_apply_begin_stamp_s_ = now().seconds();
    }
    const bool write_ok = send_traj_cartesian_velocity(vx_ms, vy_ms);
    if (new_stream_command && write_ok) {
      traj_apply_done_stamp_s_ = now().seconds();
      traj_applied_seq_ = traj_stream_seq_;
      traj_applied_vx_mm_s_ = 1000.0 * vx_ms;
      traj_applied_vy_mm_s_ = 1000.0 * vy_ms;
    }
    return;
  }

  // ── Buffered profile playback ──
  if (!traj_profile_loaded_ || traj_profile_.empty()) {
    return;
  }

  if (t > traj_profile_.back().time_s && !precise_profile_timing_) {
    send_velocity_synced(0.0, 0.0);
    reset_traj_write_cache();
    traj_running_ = false;
    traj_profile_loaded_ = false;
    clear_traj_profile();
    current_mode_ = Mode::IDLE;
    RCLCPP_INFO(get_logger(), "TRAJ profile complete → IDLE");
    return;
  }

  if (precise_profile_timing_ && traj_index_ < traj_profile_.size() - 1) {
    const auto next_switch = traj_start_time_ + std::chrono::duration_cast<
      std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(traj_profile_[traj_index_ + 1].time_s));
    const auto steady_now = std::chrono::steady_clock::now();
    if (steady_now < next_switch) {
      const double remaining_s =
        std::chrono::duration<double>(next_switch - steady_now).count();
      if (remaining_s <= 0.012) {
        std::this_thread::sleep_until(next_switch);
        elapsed = std::chrono::steady_clock::now() - traj_start_time_;
        t = std::chrono::duration<double>(elapsed).count();
      }
    }
  }

  const size_t previous_index = traj_index_;
  while (traj_index_ < traj_profile_.size() - 1 &&
         traj_profile_[traj_index_ + 1].time_s <= t) {
    traj_index_++;
  }

  publish_traj_playback(t);

  double vx_ms = traj_profile_[traj_index_].vx_mm_s / 1000.0;
  double vy_ms = traj_profile_[traj_index_].vy_mm_s / 1000.0;
  // A ClearPath velocity command persists until replaced.  For a precisely
  // timed profile, write only at the initial knot and actual switches; motor
  // API calls between knots merely consume several milliseconds and increase
  // boundary jitter.  Legacy buffered playback retains its configured write
  // behavior.
  if (precise_profile_timing_ &&
      (!last_sent_traj_velocity_valid_ || traj_index_ != previous_index))
  {
    // Reuse the latency diagnostic record for controller-owned knots.  For a
    // buffered profile the source/receive epoch is the nominal scheduled
    // boundary; apply_begin-source is therefore the actual switch-time error.
    traj_stream_seq_++;
    traj_source_stamp_s_ =
      timed_profile_start_ros_s_ + traj_profile_[traj_index_].time_s;
    traj_rx_stamp_s_ = traj_source_stamp_s_;
    traj_received_vx_mm_s_ = 1000.0 * vx_ms;
    traj_received_vy_mm_s_ = 1000.0 * vy_ms;
    traj_apply_begin_stamp_s_ = now().seconds();
    if (send_traj_cartesian_velocity(vx_ms, vy_ms, true)) {
      traj_apply_done_stamp_s_ = now().seconds();
      traj_applied_seq_ = traj_stream_seq_;
      traj_applied_vx_mm_s_ = 1000.0 * vx_ms;
      traj_applied_vy_mm_s_ = 1000.0 * vy_ms;
    }
  } else if (!precise_profile_timing_) {
    send_traj_cartesian_velocity(vx_ms, vy_ms);
  }

  if (precise_profile_timing_ &&
      traj_index_ == traj_profile_.size() - 1 &&
      t >= traj_profile_.back().time_s)
  {
    reset_traj_write_cache();
    traj_running_ = false;
    traj_profile_loaded_ = false;
    clear_traj_profile();
    current_mode_ = Mode::IDLE;
    RCLCPP_INFO(get_logger(), "Controller-timed TRAJ complete → IDLE");
  }
}

void GantryController::execute_mission()
{
  if (!move_in_progress_) return;

  // Check if position move is done
  if (is_move_done()) {
    move_in_progress_ = false;
    restore_motor_limits();
    RCLCPP_INFO(get_logger(), "Move done. Position: (%.3f, %.3f) m", cart_x_m_, cart_y_m_);
  }
}

// ============================================================================
// HARDWARE INTERFACE
// ============================================================================

bool GantryController::init_hardware()
{
  try {
    sys_mgr_ = sFnd::SysManager::Instance();

    std::vector<std::string> comHubPorts;
    sFnd::SysManager::FindComHubPorts(comHubPorts);

    if (comHubPorts.empty()) {
      RCLCPP_ERROR(get_logger(), "No SC4-HUB found");
      return false;
    }

    RCLCPP_INFO(
      get_logger(), "Found SC4-HUB on %s; opening at %d baud",
      comHubPorts[0].c_str(), teknic_baud_rate_);
    if (teknic_cmd_queue_limit_ > 0) {
      // Must be set before the port opens (otherwise the network is restarted).
      const cnErrCode qerr = infcSetCmdQueueLimit(0, teknic_cmd_queue_limit_);
      if (qerr != MN_OK) {
        RCLCPP_WARN(get_logger(), "infcSetCmdQueueLimit(%d) failed: 0x%08x; using default",
          teknic_cmd_queue_limit_, static_cast<uint32_t>(qerr));
      }
    }
    sys_mgr_->ComHubPort(
      0, comHubPorts[0].c_str(), static_cast<netRates>(teknic_baud_rate_));
    sys_mgr_->PortsOpen(1);

    port_ = &sys_mgr_->Ports(0);
    std::this_thread::sleep_for(100ms);

    if (port_->OpenState() != OPENED_ONLINE) {
      RCLCPP_ERROR(get_logger(), "Port failed to open");
      return false;
    }

    if (port_->NodeCount() < 2) {
      RCLCPP_ERROR(get_logger(), "Expected 2 motors, found %d", port_->NodeCount());
      return false;
    }

    node_a_ = &port_->Nodes(0);
    node_b_ = &port_->Nodes(1);

    RCLCPP_INFO(get_logger(), "Motor A: S/N %u", node_a_->Info.SerialNumber.Value());
    RCLCPP_INFO(get_logger(), "Motor B: S/N %u", node_b_->Info.SerialNumber.Value());

    const bool homing_a = node_a_->Motion.Homing.HomingValid();
    const bool homing_b = node_b_->Motion.Homing.HomingValid();
    RCLCPP_INFO(get_logger(), "HomingValid: motor A=%s motor B=%s",
                homing_a ? "yes" : "no", homing_b ? "yes" : "no");
    if (homing_mode_ == HomingMode::TeknicHoming && (!homing_a || !homing_b)) {
      RCLCPP_WARN(get_logger(),
                  "Teknic homing not configured in ClearView — set HOME_TO_SWITCH or use homing_mode:=sensor_inputs");
    }
    if (homing_mode_ == HomingMode::SensorInputs) {
      RCLCPP_INFO(get_logger(),
                  "Sensor-input homing: left=SC4 %zu%c back=%zu%c (no ClearView homing save)",
                  home_left_node_, home_left_input_b_ ? 'B' : 'A',
                  home_back_node_, home_back_input_b_ ? 'B' : 'A');
    }

    // Assign both motors to the same trigger group for synchronized moves
    node_a_->Motion.Adv.TriggerGroup(SYNC_TRIGGER_GROUP);
    node_b_->Motion.Adv.TriggerGroup(SYNC_TRIGGER_GROUP);
    RCLCPP_INFO(get_logger(), "Motors assigned to trigger group %zu", SYNC_TRIGGER_GROUP);

    hardware_initialized_ = true;
    return true;
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Hardware init error: %s", e.what());
    return false;
  } catch (...) {
    RCLCPP_ERROR(get_logger(), "Hardware init failed (unknown error)");
    return false;
  }
}

void GantryController::shutdown_hardware()
{
  if (sys_mgr_ && port_ && port_->OpenState() == OPENED_ONLINE) {
    sys_mgr_->PortsClose();
  }
  hardware_initialized_ = false;
}

bool GantryController::enable_motors()
{
  if (!hardware_initialized_ || estop_active_) {
    return false;
  }
  if (hardware_estop_enable_) {
    try {
      hardware_estop_input_active_ = hardware_estop_sensor_active();
    } catch (...) {
      hardware_estop_input_active_ = true;
      RCLCPP_ERROR(
        get_logger(), "Cannot enable motors: physical E-stop input read failed");
    }
    if (hardware_estop_input_active_) {
      RCLCPP_ERROR(
        get_logger(), "Cannot enable motors: physical E-stop is pressed/open");
      return false;
    }
  }
  try {
    // Clear alerts and stops
    node_a_->Status.AlertsClear();
    node_b_->Status.AlertsClear();
    node_a_->Motion.NodeStopClear();
    node_b_->Motion.NodeStopClear();

    // Enable
    node_a_->EnableReq(true);
    node_b_->EnableReq(true);
    std::this_thread::sleep_for(200ms);

    // Configure units and limits
    node_a_->VelUnit(sFnd::INode::RPM);
    node_a_->AccUnit(sFnd::INode::RPM_PER_SEC);
    node_a_->Motion.AccLimit = MAX_ACCEL_RPM_S;
    node_a_->Motion.VelLimit = MAX_MOTOR_RPM;

    node_b_->VelUnit(sFnd::INode::RPM);
    node_b_->AccUnit(sFnd::INode::RPM_PER_SEC);
    node_b_->Motion.AccLimit = MAX_ACCEL_RPM_S;
    node_b_->Motion.VelLimit = MAX_MOTOR_RPM;

    motors_enabled_ = true;
    invalidate_velocity_write_cache();
    RCLCPP_INFO(get_logger(), "Motors enabled. AccLimit=%.0f RPM/s, VelLimit=%.0f RPM",
                MAX_ACCEL_RPM_S, MAX_MOTOR_RPM);
    return true;
  } catch (...) {
    RCLCPP_ERROR(get_logger(), "Failed to enable motors");
    error_count_++;
    return false;
  }
}

void GantryController::disable_motors()
{
  try {
    if (node_a_) node_a_->EnableReq(false);
    if (node_b_) node_b_->EnableReq(false);
  } catch (...) {}
  motors_enabled_ = false;
  deferred_move_ = false;
  invalidate_velocity_write_cache();
  RCLCPP_INFO(get_logger(), "Motors disabled.");
}

void GantryController::emergency_stop()
{
  estop_active_ = true;
  // Cancel every present and queued motion source first. NodeStop below halts
  // motion already in progress; these resets prevent any mode from resuming it
  // when the physical input is released.
  traj_abort_ = true;
  clear_traj_profile();
  move_in_progress_ = false;
  deferred_move_ = false;
  drive_stop_pending_ = false;
  homing_active_ = false;
  homing_phase_ = HomingPhase::Idle;
  homing_status_ = "estopped";
  pending_run_kind_ = PendingRunKind::None;
  reset_home_input_debounce();
  jog_vx_ = 0.0;
  jog_vy_ = 0.0;
  joy_enable_held_ = false;
  zv_state_ = ZvState::IDLE;
  zv_button_held_ = false;
  try {
    if (node_a_) node_a_->Motion.NodeStop(STOP_TYPE_ABRUPT);
    if (node_b_) node_b_->Motion.NodeStop(STOP_TYPE_ABRUPT);
  } catch (...) {}
  current_mode_ = Mode::IDLE;
  invalidate_velocity_write_cache();
  RCLCPP_WARN(get_logger(), "EMERGENCY STOP");
}

void GantryController::clear_emergency_stop()
{
  if (!hardware_initialized_) return;
  try {
    node_a_->Status.AlertsClear();
    node_b_->Status.AlertsClear();
    node_a_->Motion.NodeStopClear();
    node_b_->Motion.NodeStopClear();
    node_a_->EnableReq(true);
    node_b_->EnableReq(true);
    std::this_thread::sleep_for(100ms);
  } catch (...) {
    error_count_++;
  }
  estop_active_ = false;
  motors_enabled_ = true;
  invalidate_velocity_write_cache();
  RCLCPP_INFO(get_logger(), "E-stop cleared, motors re-enabled.");
}

// ============================================================================
// ENCODER READING
// ============================================================================
void GantryController::forward_cartesian_unbiased(double & x_m, double & y_m)
{
  forward_kinematics(motor_a_pos_rad_, motor_b_pos_rad_, x_m, y_m);
}

int GantryController::read_encoders(bool with_estop)
{
  int estop_pre = -1;
  try {
    const auto t0 = std::chrono::steady_clock::now();

    const bool read_motor_velocity =
      motor_velocity_read_every_n_ <= 1 ||
      (motor_velocity_read_counter_ % motor_velocity_read_every_n_) == 0;
    motor_velocity_read_counter_++;

    // Per-transaction times in parallel mode (the time points below are sequential).
    double par_read_ms[4] = {-1.0, -1.0, -1.0, -1.0};
    int32_t raw_a = 0;
    int32_t raw_b = 0;
    double vel_a_rpm = 0.0;
    double vel_b_rpm = 0.0;
    auto t1 = t0;
    auto t2 = t0;
    auto t3 = t0;
    auto t4 = t0;
    if (motor_io_runner_) {
      // One job per motor, overlapped on the SC4 network. The E-stop input is
      // read first in its node's job so it is never later than today.
      using clk = std::chrono::steady_clock;
      double pos_a_ms = 0.0, pos_b_ms = 0.0, vel_a_ms = 0.0, vel_b_ms = 0.0;
      auto job = [&](size_t idx, sFnd::INode * node, int32_t & raw, double & vel_rpm,
          double & pos_ms, double & vel_ms) {
          if (with_estop && idx == hardware_estop_node_) {
            try {
              estop_pre = hardware_estop_sensor_active() ? 1 : 0;
            } catch (...) {
              estop_pre = 1;  // fail safe
            }
          }
          const auto a0 = clk::now();
          raw = static_cast<int32_t>(node->Motion.PosnMeasured.Value());
          const auto a1 = clk::now();
          if (read_motor_velocity) {
            vel_rpm = node->Motion.VelMeasured.Value();
          }
          const auto a2 = clk::now();
          pos_ms = std::chrono::duration<double, std::milli>(a1 - a0).count();
          vel_ms = std::chrono::duration<double, std::milli>(a2 - a1).count();
        };
      motor_io_runner_->run(
        [&] {job(0, node_a_, raw_a, vel_a_rpm, pos_a_ms, vel_a_ms);},
        [&] {job(1, node_b_, raw_b, vel_b_rpm, pos_b_ms, vel_b_ms);});
      t4 = clk::now();
      t1 = t2 = t3 = t4;
      par_read_ms[0] = pos_a_ms;
      par_read_ms[1] = pos_b_ms;
      par_read_ms[2] = vel_a_ms;
      par_read_ms[3] = vel_b_ms;
    } else {
      // Read raw encoder counts
      raw_a = static_cast<int32_t>(node_a_->Motion.PosnMeasured.Value());
      t1 = std::chrono::steady_clock::now();
      raw_b = static_cast<int32_t>(node_b_->Motion.PosnMeasured.Value());
      t2 = std::chrono::steady_clock::now();
      t3 = t2;
      t4 = t2;
      if (read_motor_velocity) {
        // Each Value() call is an SC4-HUB transaction, so we allow sparse polling.
        vel_a_rpm = node_a_->Motion.VelMeasured.Value();
        t3 = std::chrono::steady_clock::now();
        vel_b_rpm = node_b_->Motion.VelMeasured.Value();
        t4 = std::chrono::steady_clock::now();
      }
    }

    // Apply home offsets
    int32_t pos_a = raw_a - home_offset_a_;
    int32_t pos_b = raw_b - home_offset_b_;

    // Convert to radians
    motor_a_pos_rad_ = (pos_a / COUNTS_PER_REV) * 2.0 * M_PI;
    motor_b_pos_rad_ = (pos_b / COUNTS_PER_REV) * 2.0 * M_PI;

    if (read_motor_velocity) {
      // Velocities RPM → rad/s
      motor_a_vel_rads_ = vel_a_rpm * 2.0 * M_PI / 60.0;
      motor_b_vel_rads_ = vel_b_rpm * 2.0 * M_PI / 60.0;
      forward_velocity(
        motor_a_vel_rads_, motor_b_vel_rads_, cart_vx_measured_ms_, cart_vy_measured_ms_);
    }

    // Compute Cartesian state (workspace frame; home sensors → 0,0 after bias)
    forward_kinematics(motor_a_pos_rad_, motor_b_pos_rad_, cart_x_m_, cart_y_m_);
    cart_x_m_ -= homing_cart_bias_x_;
    cart_y_m_ -= homing_cart_bias_y_;

    if (homed_ && std::abs(cart_x_m_) < 0.015 && std::abs(cart_y_m_) < 0.015) {
      cart_x_m_ = 0.0;
      cart_y_m_ = 0.0;
    }

    const auto velocity_time = std::chrono::steady_clock::now();
    if (position_velocity_initialized_) {
      const double dt_s =
        std::chrono::duration<double>(velocity_time - last_position_velocity_time_).count();
      if (dt_s > 1.0e-6 && dt_s < 0.5) {
        const double raw_vx = (cart_x_m_ - last_cart_x_for_velocity_m_) / dt_s;
        const double raw_vy = (cart_y_m_ - last_cart_y_for_velocity_m_) / dt_s;
        const double alpha = position_velocity_alpha_;
        cart_vx_from_position_ms_ =
          alpha * raw_vx + (1.0 - alpha) * cart_vx_from_position_ms_;
        cart_vy_from_position_ms_ =
          alpha * raw_vy + (1.0 - alpha) * cart_vy_from_position_ms_;
      }
    } else {
      cart_vx_from_position_ms_ = 0.0;
      cart_vy_from_position_ms_ = 0.0;
      position_velocity_initialized_ = true;
    }
    last_cart_x_for_velocity_m_ = cart_x_m_;
    last_cart_y_for_velocity_m_ = cart_y_m_;
    last_position_velocity_time_ = velocity_time;

    if (cart_velocity_source_ == "position") {
      cart_vx_ms_ = cart_vx_from_position_ms_;
      cart_vy_ms_ = cart_vy_from_position_ms_;
    } else {
      cart_vx_ms_ = cart_vx_measured_ms_;
      cart_vy_ms_ = cart_vy_measured_ms_;
    }

    const auto t5 = std::chrono::steady_clock::now();
    last_pos_a_read_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    last_pos_b_read_ms_ = std::chrono::duration<double, std::milli>(t2 - t1).count();
    last_vel_a_read_ms_ = read_motor_velocity
      ? std::chrono::duration<double, std::milli>(t3 - t2).count()
      : 0.0;
    last_vel_b_read_ms_ = read_motor_velocity
      ? std::chrono::duration<double, std::milli>(t4 - t3).count()
      : 0.0;
    last_read_math_ms_ = std::chrono::duration<double, std::milli>(t5 - t4).count();
    if (par_read_ms[0] >= 0.0) {
      // Overlapped reads: report each transaction's own duration.
      last_pos_a_read_ms_ = par_read_ms[0];
      last_pos_b_read_ms_ = par_read_ms[1];
      last_vel_a_read_ms_ = read_motor_velocity ? par_read_ms[2] : 0.0;
      last_vel_b_read_ms_ = read_motor_velocity ? par_read_ms[3] : 0.0;
    }
    encoder_read_stamp_s_ = now().seconds();

  } catch (...) {
    error_count_++;
  }
  return estop_pre;
}

// ============================================================================
// SYNCHRONIZED MOTOR COMMANDS
// ============================================================================

void GantryController::trip_workspace_limit(const char * axis_label, double value_m)
{
  if (workspace_limit_tripped_) {
    return;
  }
  workspace_limit_tripped_ = true;
  RCLCPP_ERROR(
    get_logger(),
    "Workspace limit exceeded: %s = %.1f mm (limit ±%.0f mm) — E-STOP",
    axis_label, value_m * 1000.0, workspace_limit_m_ * 1000.0);
  emergency_stop();
  traj_running_ = false;
  clear_traj_profile();
  current_mode_ = Mode::IDLE;
}

bool GantryController::check_workspace_position()
{
  if (homing_active_ || current_mode_ == Mode::HOMING) {
    return true;
  }
  if (!workspace_limit_enable_ || workspace_limit_tripped_ || estop_active_) {
    return true;
  }
  const double lim = workspace_limit_m_;
  if (std::abs(cart_x_m_) > lim) {
    trip_workspace_limit("x", cart_x_m_);
    return false;
  }
  if (std::abs(cart_y_m_) > lim) {
    trip_workspace_limit("y", cart_y_m_);
    return false;
  }
  return true;
}

void GantryController::clamp_velocity_to_workspace(double & vx_ms, double & vy_ms)
{
  if (!workspace_limit_enable_) {
    return;
  }
  const double lim = workspace_limit_m_;
  const double margin = 0.002;  // 2 mm guard band

  if (cart_x_m_ >= lim - margin && vx_ms > 0.0) {
    vx_ms = 0.0;
  }
  if (cart_x_m_ <= -lim + margin && vx_ms < 0.0) {
    vx_ms = 0.0;
  }
  if (cart_y_m_ >= lim - margin && vy_ms > 0.0) {
    vy_ms = 0.0;
  }
  if (cart_y_m_ <= -lim + margin && vy_ms < 0.0) {
    vy_ms = 0.0;
  }
}

bool GantryController::send_cartesian_velocity(double vx_ms, double vy_ms)
{
  if (!check_workspace_position()) {
    return false;
  }
  clamp_velocity_to_workspace(vx_ms, vy_ms);
  vx_ms = std::clamp(vx_ms, -MAX_VEL_MS, MAX_VEL_MS);
  vy_ms = std::clamp(vy_ms, -MAX_VEL_MS, MAX_VEL_MS);
  double rpm_a, rpm_b;
  inverse_velocity(vx_ms, vy_ms, rpm_a, rpm_b);
  send_velocity_synced(rpm_a, rpm_b);
  return true;
}

void GantryController::reset_traj_write_cache()
{
  last_sent_traj_vx_ms_ = 0.0;
  last_sent_traj_vy_ms_ = 0.0;
  last_sent_traj_velocity_valid_ = false;
  last_traj_write_time_ = std::chrono::steady_clock::now();
}

bool GantryController::send_traj_cartesian_velocity(double vx_ms, double vy_ms, bool force)
{
  if (!check_workspace_position()) {
    return false;
  }
  clamp_velocity_to_workspace(vx_ms, vy_ms);
  vx_ms = std::clamp(vx_ms, -MAX_VEL_MS, MAX_VEL_MS);
  vy_ms = std::clamp(vy_ms, -MAX_VEL_MS, MAX_VEL_MS);

  if (traj_write_on_change_only_) {
    const auto now_tp = std::chrono::steady_clock::now();
    const double deadband_ms = traj_write_deadband_mm_s_ / 1000.0;
    const bool changed =
      !last_sent_traj_velocity_valid_ ||
      std::abs(vx_ms - last_sent_traj_vx_ms_) > deadband_ms ||
      std::abs(vy_ms - last_sent_traj_vy_ms_) > deadband_ms;
    const bool keepalive =
      traj_write_keepalive_s_ > 0.0 &&
      std::chrono::duration<double>(now_tp - last_traj_write_time_).count()
        >= traj_write_keepalive_s_;

    if (!force && !changed && !keepalive) {
      return true;
    }
  }

  double rpm_a = 0.0;
  double rpm_b = 0.0;
  inverse_velocity(vx_ms, vy_ms, rpm_a, rpm_b);
  send_velocity_synced(rpm_a, rpm_b);

  last_sent_traj_vx_ms_ = vx_ms;
  last_sent_traj_vy_ms_ = vy_ms;
  last_sent_traj_velocity_valid_ = true;
  last_traj_write_time_ = std::chrono::steady_clock::now();
  return true;
}

void GantryController::send_velocity_synced(double vel_a_rpm, double vel_b_rpm)
{
  if (!hardware_initialized_ || !motors_enabled_ || estop_active_) return;

  try {
    // Clamp
    vel_a_rpm = std::clamp(vel_a_rpm, -MAX_MOTOR_RPM, MAX_MOTOR_RPM);
    vel_b_rpm = std::clamp(vel_b_rpm, -MAX_MOTOR_RPM, MAX_MOTOR_RPM);

    double vel_a_cps = vel_a_rpm * COUNTS_PER_REV / 60.0;
    double vel_b_cps = vel_b_rpm * COUNTS_PER_REV / 60.0;
    vel_a_cps = apply_velocity_deadband(vel_a_cps);
    vel_b_cps = apply_velocity_deadband(vel_b_cps);
    // This is the exact command the earlier cpmForkMoveVelEx(..., MG_MOVE_VEL_IMMEDIATE)
    // call sent: sFoundation's cpmForkMoveVelEx ignores its style argument and
    // sends a regular velocity move (MG_MOVE_VEL_STYLE) through
    // iscForkMoveVelQueued. Calling that directly keeps the return code and the
    // number of move buffers left (16 per drive), which were discarded before.
    mgVelStyle style;
    style.styleCode = MG_MOVE_VEL_STYLE;
    if (velocity_write_on_change_ && last_velocity_write_valid_) {
      const auto now_tp = std::chrono::steady_clock::now();
      const bool same =
        std::abs(vel_a_cps - last_velocity_write_cps_a_) < 0.5 &&
        std::abs(vel_b_cps - last_velocity_write_cps_b_) < 0.5;
      const bool keepalive_due =
        std::chrono::duration<double>(now_tp - last_velocity_write_time_).count() >=
        velocity_write_keepalive_s_;
      if (same && !keepalive_due) {
        velocity_writes_skipped_++;
        return;
      }
    }
    const multiaddr addr_a = node_a_->Info.Ex.Addr();
    const multiaddr addr_b = node_b_->Info.Ex.Addr();
    nodelong bufs_a = -1;
    nodelong bufs_b = -1;
    cnErrCode err_a = MN_OK;
    cnErrCode err_b = MN_OK;
    if (motor_io_runner_) {
      motor_io_runner_->run(
        [&] {err_a = iscForkMoveVelQueued(addr_a, vel_a_cps, 0, style, &bufs_a);},
        [&] {err_b = iscForkMoveVelQueued(addr_b, vel_b_cps, 0, style, &bufs_b);});
    } else {
      err_a = iscForkMoveVelQueued(addr_a, vel_a_cps, 0, style, &bufs_a);
      err_b = iscForkMoveVelQueued(addr_b, vel_b_cps, 0, style, &bufs_b);
    }
    record_velocity_write('A', err_a, bufs_a);
    record_velocity_write('B', err_b, bufs_b);
    // A drive that keeps refusing velocity moves has a queue that is not
    // draining (seen on the crane 2026-12-10: motor A stayed full through
    // CSV, IDLE and JOG until an E-stop flushed it). Flush both queues and
    // resume once the axes are still, instead of dropping every command.
    const int streak_limit =
      std::max(5, static_cast<int>(std::ceil(0.05 * control_rate_hz_)));
    if (!drive_stop_pending_ &&
      std::max(mv_full_streak_a_, mv_full_streak_b_) >= streak_limit)
    {
      mv_full_recoveries_++;
      mv_full_streak_a_ = 0;
      mv_full_streak_b_ = 0;
      begin_drive_stop("Drive move buffer stuck full");
      try {
        node_a_->Status.RT.Refresh();
        node_b_->Status.RT.Refresh();
        if (node_a_->Status.RT.Value().cpm.MotionBlocked ||
          node_b_->Status.RT.Value().cpm.MotionBlocked)
        {
          node_a_->Motion.NodeStopClear();
          node_b_->Motion.NodeStopClear();
          RCLCPP_WARN(get_logger(), "Drive motion was blocked by a NodeStop; cleared it");
        }
      } catch (...) {
        error_count_++;
      }
      return;
    }
    if (err_a == MN_OK && err_b == MN_OK) {
      last_velocity_write_valid_ = true;
      last_velocity_write_cps_a_ = vel_a_cps;
      last_velocity_write_cps_b_ = vel_b_cps;
      last_velocity_write_time_ = std::chrono::steady_clock::now();
    } else {
      last_velocity_write_valid_ = false;  // retry next cycle
    }

  } catch (...) {
    error_count_++;
  }
}

double GantryController::apply_velocity_deadband(double cps) const
{
  // The drive only ever gets zero or at least the deadband speed. Below half
  // of it the command is zero; between half and the full deadband it is
  // raised to the deadband, so slow creeps (the stabilizer's return to its
  // start at < 1 mm/s) still move instead of stalling short of the target.
  const double db = velocity_deadband_cps_;
  const double a = std::abs(cps);
  if (db <= 0.0 || a >= db) return cps;
  if (a < 0.5 * db) return 0.0;
  return cps > 0.0 ? db : -db;
}

void GantryController::log_drive_status(char motor, const char * why)
{
  try {
    sFnd::INode * node = (motor == 'A') ? node_a_ : node_b_;
    node->Status.RT.Refresh();
    const auto & c = node->Status.RT.Value().cpm;
    RCLCPP_WARN(get_logger(),
      "Motor %c %s; drive status: NotReady=%d MoveBufAvail=%d AlertPresent=%d "
      "MotionBlocked=%d MoveDone=%d Disabled=%d InMotion=%d ShutdownState=%d "
      "TriggerArmed=%d", motor, why,
      static_cast<int>(c.NotReady), static_cast<int>(c.MoveBufAvail),
      static_cast<int>(c.AlertPresent), static_cast<int>(c.MotionBlocked),
      static_cast<int>(c.MoveDone), static_cast<int>(c.Disabled),
      static_cast<int>(c.InMotion), static_cast<int>(c.ShutdownState),
      static_cast<int>(c.TriggerArmed));
  } catch (...) {
    error_count_++;
  }
}

void GantryController::record_velocity_write(char motor, int err, long bufs)
{
  velocity_writes_++;
  int & last = (motor == 'A') ? last_bufs_a_ : last_bufs_b_;
  int & low = (motor == 'A') ? min_bufs_a_ : min_bufs_b_;
  int & streak = (motor == 'A') ? mv_full_streak_a_ : mv_full_streak_b_;
  if (err == MN_OK) {
    streak = 0;
    last = static_cast<int>(bufs);
    low = std::min(low, last);
    if (last <= 4) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "Motor %c move buffer nearly full: %d of 16 free (commands are queueing)", motor, last);
    }
    return;
  }
  error_count_++;
  last_write_error_code_ = static_cast<uint32_t>(err);
  if (static_cast<uint32_t>(err) == static_cast<uint32_t>(MN_ERR_CMD_MV_FULL)) {
    mv_full_errors_++;
    if (streak == 0) {
      log_drive_status(motor, "move buffer full");
    }
    streak++;
    last = 0;
    low = 0;
    RCLCPP_ERROR_THROTTLE(
      get_logger(), *get_clock(), 1000,
      "Motor %c move buffer FULL: velocity command dropped (%lu so far)",
      motor, static_cast<unsigned long>(mv_full_errors_));
  } else {
    other_write_errors_++;
    RCLCPP_ERROR_THROTTLE(
      get_logger(), *get_clock(), 1000,
      "Motor %c velocity write failed: 0x%08x", motor, static_cast<uint32_t>(err));
  }
}

void GantryController::apply_mission_move_limits(double vx_ms, double vy_ms)
{
  if (!hardware_initialized_ || !motors_enabled_) {
    return;
  }

  // (vx, vy) is the move's peak velocity along the straight line to the
  // target. Each motor gets its own share of it: in this H-frame motor A
  // travels -dx-dy and B -dx+dy, so their distances differ. With equal
  // limits (as before 2026-12-10) the motor with less to travel finished
  // first and the cart followed a dog-leg. Scaling both the velocity and the
  // acceleration limit by each motor's share makes the two trapezoids scaled
  // copies: both motors start and finish together and the cart moves in a
  // straight line. The small floors only make a near-idle motor finish early,
  // which bends the path by at most its own (tiny) travel.
  double rpm_a = 0.0;
  double rpm_b = 0.0;
  inverse_velocity(vx_ms, vy_ms, rpm_a, rpm_b);
  const double speed = std::hypot(vx_ms, vy_ms);
  const double acc_per_vel = speed > 1e-9 ? mission_move_accel_ms2_ / speed : 0.0;

  const double vel_a = std::clamp(std::abs(rpm_a), 1.0, MAX_MOTOR_RPM);
  const double vel_b = std::clamp(std::abs(rpm_b), 1.0, MAX_MOTOR_RPM);
  const double acc_a = std::clamp(std::abs(rpm_a) * acc_per_vel, 10.0, MAX_ACCEL_RPM_S);
  const double acc_b = std::clamp(std::abs(rpm_b) * acc_per_vel, 10.0, MAX_ACCEL_RPM_S);

  try {
    node_a_->Motion.VelLimit = vel_a;
    node_b_->Motion.VelLimit = vel_b;
    node_a_->Motion.AccLimit = acc_a;
    node_b_->Motion.AccLimit = acc_b;
  } catch (...) {
    error_count_++;
  }
}

void GantryController::restore_motor_limits()
{
  if (!hardware_initialized_ || !motors_enabled_) {
    return;
  }
  try {
    node_a_->Motion.VelLimit = MAX_MOTOR_RPM;
    node_b_->Motion.VelLimit = MAX_MOTOR_RPM;
    node_a_->Motion.AccLimit = MAX_ACCEL_RPM_S;
    node_b_->Motion.AccLimit = MAX_ACCEL_RPM_S;
  } catch (...) {
    error_count_++;
  }
}

void GantryController::send_position_synced(int32_t pos_a_counts, int32_t pos_b_counts)
{
  if (!hardware_initialized_ || !motors_enabled_ || estop_active_) return;

  invalidate_velocity_write_cache();
  try {
    // Clear previous move done flags
    node_a_->Motion.MoveWentDone();
    node_b_->Motion.MoveWentDone();

    // Send triggered position moves (absolute, queued)
    node_a_->Motion.Adv.MovePosnStart(pos_a_counts, true, true, false);
    node_b_->Motion.Adv.MovePosnStart(pos_b_counts, true, true, false);

    // Fire both simultaneously
    port_->Adv.TriggerMovesInGroup(SYNC_TRIGGER_GROUP);

  } catch (...) {
    error_count_++;
  }
}

void GantryController::send_velocity_immediate(size_t motor_idx, double vel_cps)
{
  if (!hardware_initialized_ || !motors_enabled_ || estop_active_) return;
  invalidate_velocity_write_cache();
  try {
    sFnd::INode * node = (motor_idx == 0) ? node_a_ : node_b_;
    mgVelStyle style;
    style.styleCode = MG_MOVE_VEL_STYLE_TRIG;
    cpmForkMoveVelEx(node->Info.Ex.Addr(), vel_cps, 0, style);
  } catch (...) {
    error_count_++;
  }
}

bool GantryController::is_move_done()
{
  try {
    return node_a_->Motion.MoveIsDone() && node_b_->Motion.MoveIsDone();
  } catch (...) {
    error_count_++;
    return false;
  }
}

// ============================================================================
// COREXY KINEMATICS
// ============================================================================

void GantryController::forward_kinematics(
  double motor_a_rad, double motor_b_rad,
  double & x_m, double & y_m)
{
  // Motor radians → linear displacement at belt
  double la = motor_a_rad * R_EFF;  // linear A
  double lb = motor_b_rad * R_EFF;  // linear B

  // CoreXY forward: derived from inverse
  // inverse: la = -x - y, lb = -x + y
  // forward: x = -(la + lb)/2, y = (lb - la)/2
  x_m = -(la + lb) / 2.0;
  y_m = (lb - la) / 2.0;
}

void GantryController::forward_velocity(
  double motor_a_rads, double motor_b_rads,
  double & vx_ms, double & vy_ms)
{
  double va = motor_a_rads * R_EFF;
  double vb = motor_b_rads * R_EFF;
  vx_ms = -(va + vb) / 2.0;
  vy_ms = (vb - va) / 2.0;
}

void GantryController::inverse_velocity(
  double vx_ms, double vy_ms,
  double & motor_a_rpm, double & motor_b_rpm)
{
  // Cartesian m/s → motor linear velocity m/s
  // la = -vx - vy, lb = -vx + vy
  double la = -vx_ms - vy_ms;
  double lb = -vx_ms + vy_ms;

  // Linear → angular (rad/s) at motor shaft
  double wa = la / R_EFF;
  double wb = lb / R_EFF;

  // rad/s → RPM
  motor_a_rpm = wa * 60.0 / (2.0 * M_PI);
  motor_b_rpm = wb * 60.0 / (2.0 * M_PI);
}

void GantryController::inverse_position(
  double x_m, double y_m,
  int32_t & motor_a_counts, int32_t & motor_b_counts)
{
  // Cartesian meters → motor linear displacement
  double la = -x_m - y_m;
  double lb = -x_m + y_m;

  // Linear → motor radians
  double ra = la / R_EFF;
  double rb = lb / R_EFF;

  // Radians → encoder counts (absolute, relative to home)
  motor_a_counts = static_cast<int32_t>(ra * COUNTS_PER_REV / (2.0 * M_PI));
  motor_b_counts = static_cast<int32_t>(rb * COUNTS_PER_REV / (2.0 * M_PI));
}

// ============================================================================
// CSV PROFILE LOADER
// ============================================================================

bool GantryController::load_csv_profile(const std::string & path)
{
  csv_profile_.clear();

  std::ifstream file(path);
  if (!file.is_open()) {
    RCLCPP_ERROR(get_logger(), "Cannot open CSV: %s", path.c_str());
    return false;
  }

  std::string line;
  // Skip header line
  std::getline(file, line);

  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#') continue;

    std::istringstream ss(line);
    CsvEntry entry;
    char comma;
    if (ss >> entry.time_s >> comma >> entry.vx_mm_s >> comma >> entry.vy_mm_s) {
      csv_profile_.push_back(entry);
    }
  }

  if (csv_profile_.empty()) {
    RCLCPP_ERROR(get_logger(), "CSV file empty or invalid format");
    return false;
  }

  RCLCPP_INFO(get_logger(), "CSV: %zu entries, %.3f to %.3f sec",
              csv_profile_.size(), csv_profile_.front().time_s, csv_profile_.back().time_s);
  return true;
}

}  // namespace gantry_control

// ============================================================================
// MAIN
// ============================================================================
int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<gantry_control::GantryController>();
  rclcpp::on_shutdown([node]() {
    if (node) {
      node->shutdown_for_exit();
    }
  });
  try {
    rclcpp::spin(node);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(node->get_logger(), "spin exception: %s", e.what());
  }
  node->shutdown_for_exit();
  rclcpp::shutdown();
  return 0;
}
