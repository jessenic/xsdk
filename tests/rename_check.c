// Renaming and removing what's in use, as a title replacing its own files does: a file another handle holds open, and
// the running XEX itself, held open the way a host holds the file it reads its assemblies from. The checks go through
// rename, unlink and open. After them every way of asking the kernel for a rename is tried and its status logged, with
// nothing expected of it: the replace flag, a target that's there or not, each name by its drive or by its device, and
// the source opened sharing all or nothing.
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "xsdk/kernel.h"
#include "xsdk/log.h"

enum { PATH_BYTES = 512, IMAGE_BYTES = 400, SHARE_ALL = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE };

#define FOLDER "game:/rename_check"

static unsigned passed_count;
static unsigned failed_count;

static void check(const char *name, bool passed)
{
	xsdk_log_write("%s: %s", passed ? "PASS" : "FAIL", name);
	passed_count += passed;
	failed_count += !passed;
}

static void check_ok(const char *name, int result)
{
	if (result != 0)
		xsdk_log_write("  %s: result %d, errno %d", name, result, errno);
	check(name, result == 0);
}

static bool write_text(const char *path, const char *text)
{
	const int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0666);
	if (fd < 0)
		return false;
	const size_t bytes = strlen(text);
	const bool written = write(fd, text, bytes) == (ssize_t)bytes;
	return close(fd) == 0 && written;
}

static bool reads(int fd, const char *text)
{
	char buffer[32] = { 0 };
	const size_t bytes = strlen(text);
	return pread(fd, buffer, sizeof(buffer) - 1, 0) == (ssize_t)bytes && memcmp(buffer, text, bytes) == 0;
}

static void check_held_file(void)
{
	struct stat info;
	check("held.txt written", write_text(FOLDER "/held.txt", "held"));
	const int held = open(FOLDER "/held.txt", O_RDONLY);
	check("held.txt open", held >= 0);
	check_ok("rename held.txt while it's open", rename(FOLDER "/held.txt", FOLDER "/moved.txt"));
	check("the open handle still reads it", reads(held, "held"));
	check("it's at the new name", stat(FOLDER "/moved.txt", &info) == 0 && stat(FOLDER "/held.txt", &info) != 0);
	check("over.txt written", write_text(FOLDER "/over.txt", "over"));
	// Logged, not checked: whether an open file may be replaced is the kernel's to say.
	const int over = rename(FOLDER "/over.txt", FOLDER "/moved.txt");
	xsdk_log_write("INFO: rename over a file that's open: result %d, errno %d", over, over ? errno : 0);
	check_ok("unlink the file while it's open", unlink(FOLDER "/moved.txt"));
	check("the open handle reads it still", over == 0 || reads(held, "held"));
	check_ok("close it", close(held));
	check("gone once closed", stat(FOLDER "/moved.txt", &info) != 0 && errno == ENOENT);
	(void)unlink(FOLDER "/over.txt");
	// Into another folder with both names through game:, which the kernel refuses as a new name: rename gives it the
	// folder's device.
	check("across.txt written", write_text(FOLDER "/across.txt", "across"));
	(void)mkdir(FOLDER "/into", 0777);
	check_ok("rename into another folder, both names through game:",
		rename(FOLDER "/across.txt", FOLDER "/into/across.txt"));
	check("it's in the other folder",
		stat(FOLDER "/into/across.txt", &info) == 0 && stat(FOLDER "/across.txt", &info) != 0);
	(void)unlink(FOLDER "/into/across.txt");
	(void)unlink(FOLDER "/across.txt");
	(void)rmdir(FOLDER "/into");
}

// The running XEX by its device path, and its folder with the closing backslash.
static char image[IMAGE_BYTES];
static char image_folder[IMAGE_BYTES];

static void check_running_image(void)
{
	struct stat info;
	char aside[PATH_BYTES];
	snprintf(aside, sizeof aside, "%srename_check\\image.bak", image_folder);
	const int held = open(image, O_RDONLY);
	check("the running XEX opens to read", held >= 0);
	check_ok("rename the running XEX into a folder, held open", rename(image, aside));
	check("it's there", stat(aside, &info) == 0 && stat(image, &info) != 0);
	char magic[4] = { 0 };
	check("the open handle still reads it", pread(held, magic, 4, 0) == 4 && memcmp(magic, "XEX2", 4) == 0);
	check("a file written at its old name", write_text(image, "new"));
	check_ok("and removed", unlink(image));
	check_ok("rename it back", rename(aside, image));
	check("it's back", stat(image, &info) == 0);
	if (held >= 0)
		check_ok("close it", close(held));
}

static NTSTATUS open_nt(const char *path, uint32_t access, uint32_t share, HANDLE *handle)
{
	const ANSI_STRING name = { (uint16_t)strlen(path), (uint16_t)(strlen(path) + 1), path };
	const OBJECT_ATTRIBUTES attributes = { path[0] == '\\' ? 0 : OB_DOS_DEVICES, &name, 0 };
	IO_STATUS_BLOCK io;
	*handle = 0;
	return NtCreateFile(handle, access | SYNCHRONIZE, &attributes, &io, NULL, FILE_ATTRIBUTE_NORMAL, share, FILE_OPEN,
		FILE_SYNCHRONOUS_IO_NONALERT);
}

static void try_rename(bool by_device_from, bool by_device_to, bool replace, bool target_there, bool share_all)
{
	char from[PATH_BYTES];
	char to[PATH_BYTES];
	snprintf(from, sizeof from, "%srename_check\\m.txt", by_device_from ? image_folder : "game:\\");
	snprintf(to, sizeof to, "%srename_check\\sub\\m.txt", by_device_to ? image_folder : "game:\\");
	(void)unlink(FOLDER "/sub/m.txt");
	if (!write_text(FOLDER "/m.txt", "m") || (target_there && !write_text(FOLDER "/sub/m.txt", "old"))) {
		xsdk_log_write("INFO: the files for a try weren't written, errno %d", errno);
		return;
	}
	HANDLE handle;
	const NTSTATUS opened = open_nt(from, DELETE, share_all ? SHARE_ALL : 0, &handle);
	NTSTATUS renamed = 0;
	if (NT_SUCCESS(opened)) {
		const uint16_t length = (uint16_t)strlen(to);
		const FILE_RENAME_INFORMATION information = { .replace_if_exists = replace,
			.name = { .length = length, .maximum_length = (uint16_t)(length + 1), .pointer = to } };
		IO_STATUS_BLOCK io;
		renamed = NtSetInformationFile(handle, &io, &information, sizeof(information), FILE_RENAME_INFORMATION_CLASS);
		(void)NtClose(handle);
	}
	xsdk_log_write("INFO: from %s to %s, replace %d, target %s, sharing %s: open 0x%08X, rename 0x%08X",
		by_device_from ? "device" : "game:", by_device_to ? "device" : "game:", replace, target_there ? "there" : "absent",
		share_all ? "all" : "nothing", (unsigned)opened, (unsigned)renamed);
}

int main(void)
{
	xsdk_log_write("rename_check: renaming and removing what's in use");
	const size_t image_bytes = strlen(ExLoadedImageName);
	const char *const name = strrchr(ExLoadedImageName, '\\');
	if (!name || image_bytes >= IMAGE_BYTES) {
		xsdk_log_write("rename_check: no folder in the image's name");
		return 1;
	}
	memcpy(image, ExLoadedImageName, image_bytes + 1);
	memcpy(image_folder, ExLoadedImageName, (size_t)(name - ExLoadedImageName) + 1);
	(void)mkdir(FOLDER, 0777);
	(void)mkdir(FOLDER "/sub", 0777);
	check_held_file();
	check_running_image();
	for (unsigned i = 0; i < 32; i++)
		try_rename(i & 16, i & 8, i & 4, i & 2, i & 1);
	(void)unlink(FOLDER "/m.txt");
	(void)unlink(FOLDER "/sub/m.txt");
	(void)rmdir(FOLDER "/sub");
	(void)rmdir(FOLDER);
	xsdk_log_write("rename_check: %u passed, %u failed", passed_count, failed_count);
	return failed_count != 0;
}
