//! Writes the phone-rtc files that hold secrets: TLS identity, pairing store and QR invite.

use std::fs::{self, File};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// Replaces `path` in one step with a file only the current user can open. On any error the old
/// file is untouched and the temporary file is gone.
pub fn write_private_file(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    // A leftover from a crash must go: opening an existing file would keep its permissions.
    match fs::remove_file(&tmp) {
        Err(e) if e.kind() != ErrorKind::NotFound => {
            return Err(e).with_context(|| format!("removing old {}", tmp.display()));
        }
        _ => {}
    }
    let written = write_new(&tmp, bytes).and_then(|()| fs::rename(&tmp, path));
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written.with_context(|| format!("writing {}", path.display()))
}

fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = create_private(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

/// Some file systems ignore permissions without an error, so both versions read them back.
fn not_restricted() -> io::Error {
    io::Error::new(ErrorKind::Unsupported, "this file system cannot restrict the file to the current user")
}

#[cfg(unix)]
fn create_private(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let file = File::options().write(true).create_new(true).mode(0o600).open(path)?;
    if file.metadata()?.permissions().mode() & 0o077 != 0 {
        return Err(not_restricted());
    }
    Ok(file)
}

/// Win32 instead of icacls: the DACL is there from creation, so nobody can open the file before it.
#[cfg(windows)]
fn create_private(path: &Path) -> io::Result<File> {
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::FromRawHandle;
    use windows_sys::Win32::Foundation::{GENERIC_WRITE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
    use windows_sys::Win32::Storage::FileSystem::{CreateFileW, CREATE_NEW, FILE_ATTRIBUTE_NORMAL};

    let wanted = acl::current_user_only()?;
    let attributes = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: wanted.0,
        bInheritHandle: 0,
    };
    let name: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: `name` is NUL-terminated, and `attributes` and `wanted` outlive the call.
    let handle = unsafe {
        CreateFileW(
            name.as_ptr(),
            GENERIC_WRITE,
            0,
            &attributes,
            CREATE_NEW,
            FILE_ATTRIBUTE_NORMAL,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the handle is valid and nothing else owns it.
    let file = unsafe { File::from_raw_handle(handle) };
    if acl::sddl(&acl::of_file(&file)?)? != acl::sddl(&wanted)? {
        return Err(not_restricted());
    }
    Ok(file)
}

#[cfg(windows)]
mod acl {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::ptr::null_mut;

    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Authorization::{
        ConvertSecurityDescriptorToStringSecurityDescriptorW, ConvertSidToStringSidW,
        ConvertStringSecurityDescriptorToSecurityDescriptorW, GetSecurityInfo, SDDL_REVISION_1,
        SE_FILE_OBJECT,
    };
    use windows_sys::Win32::Security::{
        GetTokenInformation, TokenUser, DACL_SECURITY_INFORMATION, OWNER_SECURITY_INFORMATION, TOKEN_QUERY,
        TOKEN_USER,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    /// Memory that Windows allocated for us with `LocalAlloc`.
    pub struct Local(pub *mut c_void);

    impl Drop for Local {
        fn drop(&mut self) {
            // SAFETY: the pointer came from an API that asks for `LocalFree`, and is freed once.
            unsafe { LocalFree(self.0) };
        }
    }

    fn check(ok: i32) -> io::Result<()> {
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// SAFETY: `text` must hold a NUL-terminated UTF-16 string.
    unsafe fn read_wide(text: &Local) -> String {
        let start = text.0.cast::<u16>();
        let mut len = 0;
        while *start.add(len) != 0 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(start, len))
    }

    fn current_user_sid() -> io::Result<String> {
        // TOKEN_USER plus the longest SID (68 bytes), in u64s for its alignment.
        let mut user = [0u64; 16];
        let mut text = null_mut();
        // SAFETY: every out pointer is valid for its call, the buffer size is passed in bytes, and
        // `user` holds an initialized TOKEN_USER once GetTokenInformation succeeds.
        unsafe {
            let mut token = null_mut();
            check(OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token))?;
            let token = OwnedHandle::from_raw_handle(token);
            let (size, mut needed) = (std::mem::size_of_val(&user) as u32, 0);
            let buffer = user.as_mut_ptr().cast();
            check(GetTokenInformation(token.as_raw_handle(), TokenUser, buffer, size, &mut needed))?;
            let sid = (*user.as_ptr().cast::<TOKEN_USER>()).User.Sid;
            check(ConvertSidToStringSidW(sid, &mut text))?;
            Ok(read_wide(&Local(text.cast())))
        }
    }

    /// Owned by the current user, inheriting nothing, with one entry: full access for that user.
    pub fn current_user_only() -> io::Result<Local> {
        let sid = current_user_sid()?;
        let text: Vec<u16> = format!("O:{sid}D:P(A;;FA;;;{sid})").encode_utf16().chain([0]).collect();
        let mut descriptor = null_mut();
        // SAFETY: `text` is NUL-terminated and the out pointer is valid.
        check(unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                text.as_ptr(),
                SDDL_REVISION_1,
                &mut descriptor,
                null_mut(),
            )
        })?;
        Ok(Local(descriptor))
    }

    pub fn of_file(file: &File) -> io::Result<Local> {
        let mut descriptor = null_mut();
        // SAFETY: the handle is open for the whole call and the unused out pointers may be null.
        let status = unsafe {
            GetSecurityInfo(
                file.as_raw_handle(),
                SE_FILE_OBJECT,
                OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                &mut descriptor,
            )
        };
        if status != 0 {
            return Err(io::Error::from_raw_os_error(status as i32));
        }
        Ok(Local(descriptor))
    }

    /// Owner and DACL in Windows' own text form, which makes two descriptors comparable.
    pub fn sddl(descriptor: &Local) -> io::Result<String> {
        let mut text = null_mut();
        // SAFETY: the descriptor is valid and the text is NUL-terminated on success.
        unsafe {
            check(ConvertSecurityDescriptorToStringSecurityDescriptorW(
                descriptor.0,
                SDDL_REVISION_1,
                OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                &mut text,
                null_mut(),
            ))?;
            Ok(read_wide(&Local(text.cast())))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("taff-private-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> =
            fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }

    #[test]
    fn creates_parents_replaces_the_old_file_and_leaves_no_temporary() {
        let dir = test_dir("replace");
        let path = dir.join("new").join("phones.json");
        write_private_file(&path, b"one").unwrap();
        // Left behind by a crash, with permissions this helper did not choose.
        fs::write(dir.join("new").join("phones.json.tmp"), b"stale").unwrap();
        write_private_file(&path, b"two").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"two");
        assert_eq!(names(path.parent().unwrap()), ["phones.json"]);
        assert_only_current_user(&path);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_failed_temporary_write_keeps_the_old_file() {
        let dir = test_dir("tmp-fail");
        let path = dir.join("phones.json");
        write_private_file(&path, b"old").unwrap();
        // A directory in the temporary file's place makes the write fail before the rename.
        fs::create_dir(dir.join("phones.json.tmp")).unwrap();
        let err = write_private_file(&path, b"new").unwrap_err();
        assert!(format!("{err:#}").contains("phones.json"), "{err:#}");
        assert_eq!(fs::read(&path).unwrap(), b"old");
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Holding the old file open without delete sharing makes Windows refuse the replacement.
    #[cfg(windows)]
    #[test]
    fn a_failed_replace_keeps_the_old_file_and_removes_the_temporary() {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        let dir = test_dir("rename-fail");
        let path = dir.join("phones.json");
        write_private_file(&path, b"old").unwrap();
        let held = fs::OpenOptions::new().read(true).share_mode(FILE_SHARE_READ).open(&path).unwrap();
        assert!(write_private_file(&path, b"new").is_err());
        assert_eq!(fs::read(&path).unwrap(), b"old");
        assert_eq!(names(&dir), ["phones.json"]);
        drop(held);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A plain file inherits the folder's access; the helper's file must not, even when it
    /// replaces one that did.
    #[test]
    fn only_the_current_user_gets_access() {
        let dir = test_dir("acl");
        let path = dir.join("phones.json");
        fs::write(&path, b"inherited").unwrap();
        write_private_file(&path, b"secret").unwrap();
        assert_only_current_user(&path);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    fn assert_only_current_user(path: &Path) {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(fs::metadata(path).unwrap().permissions().mode() & 0o777, 0o600);
    }

    /// Reads the DACL back through .NET, so the check shares no code with the writer.
    #[cfg(windows)]
    fn assert_only_current_user(path: &Path) {
        const SCRIPT: &str = "$ErrorActionPreference='Stop';\
            $sid=[System.Security.Principal.SecurityIdentifier];\
            $me=[System.Security.Principal.WindowsIdentity]::GetCurrent().User;\
            $acl=[System.IO.File]::GetAccessControl($env:TAFF_ACL_PATH);\
            $rules=@($acl.GetAccessRules($true,$true,$sid));\
            Write-Output ('protected='+$acl.AreAccessRulesProtected);\
            Write-Output ('owner_is_me='+$acl.GetOwner($sid).Equals($me));\
            foreach($r in $rules){Write-Output ('rule me='+$r.IdentityReference.Equals($me)+' '+$r.AccessControlType+' '+$r.FileSystemRights+' inherited='+$r.IsInherited)}";
        let out = std::process::Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-Command", SCRIPT])
            .env("TAFF_ACL_PATH", path)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let text = String::from_utf8(out.stdout).unwrap();
        assert_eq!(
            text.lines().collect::<Vec<_>>(),
            ["protected=True", "owner_is_me=True", "rule me=True Allow FullControl inherited=False"]
        );
    }
}
