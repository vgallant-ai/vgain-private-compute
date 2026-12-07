package clockcheck

import (
	"time"

	"golang.org/x/sys/unix"
)

// StepClock moves CLOCK_REALTIME by d. It needs CAP_SYS_TIME; in a TD the
// guest kernel's clock is the enclave's own (the host cannot set it after
// boot: the agent policy refuses SetGuestDateTime).
func StepClock(d time.Duration) error {
	var ts unix.Timespec
	if err := unix.ClockGettime(unix.CLOCK_REALTIME, &ts); err != nil {
		return err
	}
	ts = unix.NsecToTimespec(ts.Nano() + int64(d))
	return unix.ClockSettime(unix.CLOCK_REALTIME, &ts)
}
