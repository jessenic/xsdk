#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "bar_scene.h"
#include "xsdk/gpu.h"
#include "xsdk/kernel.h"
#include "xsdk/log.h"
#include "xsdk/present.h"
#include "xsdk/terminate.h"
#include "xsdk/thread.h"
#include "xsdk/xam.h"

// Whether a message box opened as the title ends stays up over the dashboard (docs/HARDWARE.md, "A message box as the
// title ends"). After 3 s of the moving bar a second thread ends the title with _exit, as a failing app's does, and
// xsdk_on_exit's routine opens the box with raw calls and waits. Nobody need press anything. The name of the .xex, or of
// the folder it's in, picks the variant, probe_end_box_<frames>_<wait>:
//   frames: swap, the bar goes on until xsdk closes the display; still, no frame comes from before the box on;
//           raw, the bar goes on and XAM's terminate is called from the routine, with none of xsdk's closes.
//   wait:   the milliseconds from the call to the end, or open: until XAM says its UI opened (5 s at most), then 1 s.
// probe_end_box_relaunch opens no box as it ends: it starts itself again, and that run shows the box over its own
// frames and ends once it's answered.

enum {
	BUFFERS = 3,
	SWAP_INTERVAL = 1,
	BAR_ARGB = 0xFF00FFFF,
	RELAUNCHED_BAR_ARGB = 0xFFFF8000,
	BEGIN_TIMEOUT_MS = 5000,
	RUN_MS = 3000,
	STOP_FRAMES_MS = 200,
	OPEN_TIMEOUT_MS = 5000,
	OPEN_MARGIN_MS = 1000,
	ANSWER_TIMEOUT_MS = 120000,
	EXIT_STATUS = 3,
	TIME_UNITS_PER_MS = 10000,
};

typedef enum { FRAMES_SWAP, FRAMES_STILL, FRAMES_RAW, RELAUNCH } Variant;

static const uint16_t box_title[] = u"probe_end_box";
static const uint16_t box_text[] = u"The title opened this box as it ended.\n\nPress A.";
static const uint16_t box_button[] = u"OK";
static const uint16_t *const box_buttons[] = { box_button };

static Variant variant;
static bool wait_for_open;
static uint32_t wait_ms;
static volatile uint32_t frames;
static volatile bool frames_stop;
static volatile bool frames_stopped;
// Static, as XAM writes them when the box closes.
static XAM_OVERLAPPED overlapped;
static uint32_t pressed = UINT32_MAX;

static uint32_t now_ms(void)
{
	uint64_t time;
	KeQuerySystemTime(&time);
	return (uint32_t)(time / TIME_UNITS_PER_MS);
}

static const char *own_name(void)
{
	const char *const path = ExLoadedImageName ? ExLoadedImageName : "";
	const char *const name = strrchr(path, '\\');
	return name ? name + 1 : path;
}

static bool read_variant(void)
{
	static const char prefix[] = "probe_end_box_";
	const char *name = strstr(ExLoadedImageName ? ExLoadedImageName : "", prefix);
	if (!name)
		return false;
	name += sizeof prefix - 1;
	if (strncmp(name, "relaunch", 8) == 0) {
		variant = RELAUNCH;
		return true;
	}
	char wait[8] = "";
	if (sscanf(name, "swap_%7[a-z0-9]", wait) == 1)
		variant = FRAMES_SWAP;
	else if (sscanf(name, "still_%7[a-z0-9]", wait) == 1)
		variant = FRAMES_STILL;
	else if (sscanf(name, "raw_%7[a-z0-9]", wait) == 1)
		variant = FRAMES_RAW;
	wait_for_open = strcmp(wait, "open") == 0;
	return wait_for_open || sscanf(wait, "%u", (unsigned *)&wait_ms) == 1;
}

static uint32_t open_box(void)
{
	return xsdk_xam_message_box(XSDK_XAM_USER_NONE, box_title, box_text, box_buttons, 1, &pressed, &overlapped);
}

// In the thread that ends the title, as the host's record of a bad end runs: no stdio and no malloc.
static void on_exit_box(int status, int signal)
{
	(void)signal;
	const uint32_t frames_before = frames;
	const uint32_t start = now_ms();
	const uint32_t result = open_box();
	xsdk_log_write("box: status %d, XamShowMessageBoxUI 0x%08X after %u ms", status, (unsigned)result,
		(unsigned)(now_ms() - start));
	uint32_t opened_ms = 0;
	bool open = false;
	for (uint32_t end_ms = wait_for_open ? OPEN_TIMEOUT_MS : wait_ms;;) {
		const uint32_t elapsed = now_ms() - start;
		if (!open && xsdk_system_ui_open()) {
			open = true;
			opened_ms = elapsed;
			if (wait_for_open)
				end_ms = elapsed + OPEN_MARGIN_MS;
		}
		if (elapsed >= end_ms)
			break;
		(void)xsdk_thread_sleep(1);
	}
	if (open)
		xsdk_log_write("box: XAM said its UI opened after %u ms", (unsigned)opened_ms);
	else
		xsdk_log_write("box: XAM hasn't said its UI opened");
	xsdk_log_write("box: ending %u ms after the call, %u frames since", (unsigned)(now_ms() - start),
		(unsigned)(frames - frames_before));
	if (variant == FRAMES_RAW) {
		xsdk_log_write("exit: status %d, by XamLoaderTerminateTitle at once, with no closes", status);
		xsdk_log_close();
		XamLoaderTerminateTitle();
		for (;;)
			(void)xsdk_thread_sleep(1000);
	}
}

static uint32_t end_title(void *context)
{
	(void)context;
	(void)xsdk_thread_sleep(RUN_MS);
	if (variant == FRAMES_STILL) {
		frames_stop = true;
		while (!frames_stopped)
			(void)xsdk_thread_sleep(1);
		(void)xsdk_thread_sleep(STOP_FRAMES_MS);
	}
	if (variant == RELAUNCH) {
		const uint32_t ended = now_ms();
		char path[64];
		(void)snprintf(path, sizeof path, "game:\\%s", own_name());
		const int launched = xsdk_launch_at_exit(path, &ended, sizeof ended);
		xsdk_log_write("relaunch: xsdk_launch_at_exit(%s) gave %d", path, launched);
	} else {
		xsdk_on_exit(on_exit_box);
	}
	xsdk_log_write("ending from another thread than the frames', %u frames in", (unsigned)frames);
	_exit(EXIT_STATUS);
}

// The run that was started again: the box over this run's frames, up to its answer. True once it's done with.
static bool relaunched_box(uint32_t ended)
{
	static enum { TO_OPEN, OPENED, ANSWERED } state;
	static uint32_t start;
	static bool seen_open;
	const bool open = xsdk_system_ui_open();
	if (state == TO_OPEN) {
		start = now_ms();
		const uint32_t result = open_box();
		xsdk_log_write("relaunched: XamShowMessageBoxUI 0x%08X, %u ms after the run before ended", (unsigned)result,
			(unsigned)(start - ended));
		if (result != ERROR_IO_PENDING)
			return true;
		state = OPENED;
	}
	if (open && !seen_open)
		xsdk_log_write("relaunched: XAM said its UI opened after %u ms", (unsigned)(now_ms() - start));
	seen_open |= open;
	if (state == OPENED) {
		const uint32_t result = xsdk_xam_wait(&overlapped, 0, NULL);
		if (result != ERROR_IO_INCOMPLETE) {
			xsdk_log_write("relaunched: answered: 0x%08X, button %u", (unsigned)result, (unsigned)pressed);
			state = ANSWERED;
		} else if (now_ms() - start >= ANSWER_TIMEOUT_MS) {
			xsdk_log_write("relaunched: no answer");
			return true;
		}
	}
	// Ending under XAM's UI may hang, so its closing is waited for.
	return state == ANSWERED && !open;
}

int main(void)
{
	uint32_t ended = 0;
	const bool relaunched = xsdk_launch_data(&ended, sizeof ended) == sizeof ended;
	if (!read_variant()) {
		xsdk_log_write("probe_end_box: %s names no variant (tests/probe_end_box.c)", ExLoadedImageName);
		return 1;
	}
	xsdk_log_write("probe_end_box: %s%s", ExLoadedImageName, relaunched ? ", started again" : "");
	// The listener is to be there before the box opens.
	(void)xsdk_system_ui_open();
	BarScene scene;
	uint32_t width = 0;
	uint32_t height = 0;
	if (!NT_SUCCESS(xsdk_gpu_open()) || !bar_scene_open(&scene, relaunched ? RELAUNCHED_BAR_ARGB : BAR_ARGB) ||
		!NT_SUCCESS(xsdk_present_open(XSDK_DISPLAY_720P, BUFFERS, SWAP_INTERVAL, &width, &height))) {
		xsdk_log_write("probe_end_box: no GPU");
		return 1;
	}
	HANDLE ender;
	if (!relaunched) {
		const NTSTATUS status = xsdk_thread_create_on(&ender, 0, end_title, NULL, 2);
		if (!NT_SUCCESS(status)) {
			xsdk_log_write("probe_end_box: no thread to end it: 0x%08X", (unsigned)status);
			return 1;
		}
		(void)NtClose(ender);
	}
	while (!frames_stop) {
		uint32_t address;
		if (!NT_SUCCESS(xsdk_present_begin(&address, BEGIN_TIMEOUT_MS)))
			continue;
		bar_scene_draw(&scene, frames, address);
		xsdk_present_end();
		frames = frames + 1;
		if (relaunched && frames > 1 && relaunched_box(ended))
			return 0;
	}
	frames_stopped = true;
	for (;;)
		(void)xsdk_thread_sleep(1000);
}
