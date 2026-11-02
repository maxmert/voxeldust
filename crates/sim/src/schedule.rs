//! ★ THE ONE SCHEDULE CONSTRUCTOR (the move to Bevy 0.20, UP3 item 4; R2; the migration design §4.6): every tick
//! schedule — a node's (`vd_node::app::build_app`) and every test rig's — is made here, on the single-threaded executor,
//! so a rig never runs another executor than production (Bevy picks its multi-threaded one by default when its feature is
//! on) and the executor's name changes in one place when Bevy moves (`ExecutorKind` gave way to `set_executor` in 0.19).
//!
//! **Example.** A gateway test builds its schedule with [`tick_schedule`] and registers the gateway's systems on it: they
//! run one after another in the order the node's own build would run them.

use bevy_ecs::schedule::{Schedule, SingleThreadedExecutor};

/// A tick schedule on the single-threaded executor.
#[must_use]
pub fn tick_schedule() -> Schedule {
    let mut schedule = Schedule::default();
    schedule.set_executor(SingleThreadedExecutor::new());
    schedule
}

#[cfg(test)]
mod tests {
    use super::tick_schedule;
    use bevy_ecs::prelude::{IntoScheduleConfigs, ResMut, Resource, World};

    #[derive(Resource, Default)]
    struct Steps(Vec<u8>);

    fn one(mut s: ResMut<Steps>) {
        s.0.push(1);
    }
    fn two(mut s: ResMut<Steps>) {
        s.0.push(2);
    }

    /// The schedule runs its systems in their stated order on the calling thread.
    #[test]
    fn a_tick_schedule_runs_its_systems_in_order() {
        let mut world = World::new();
        world.init_resource::<Steps>();
        let mut schedule = tick_schedule();
        schedule.add_systems((one, two).chain());
        schedule.run(&mut world);
        assert_eq!(world.resource::<Steps>().0, vec![1, 2]);
    }
}
