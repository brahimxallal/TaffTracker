LOCAL_PATH := $(call my-dir)

include $(CLEAR_VARS)

LOCAL_MODULE := taff_gst_rtc
LOCAL_SRC_FILES := taff_gst_rtc.c
LOCAL_CFLAGS := -std=gnu11 -Wall -Wextra -Werror
LOCAL_SHARED_LIBRARIES := gstreamer_android
LOCAL_LDLIBS := -llog -landroid

include $(BUILD_SHARED_LIBRARY)

ifndef GSTREAMER_ROOT_ANDROID
$(error GSTREAMER_ROOT_ANDROID is not defined; pass it from Gradle or set the environment variable)
endif

# Official GStreamer Android universal tarballs use arm64 / armv7 / x86 / x86_64
# subdirectories rather than Android NDK ABI names.
ifeq ($(TARGET_ARCH_ABI),armeabi-v7a)
GSTREAMER_ROOT := $(GSTREAMER_ROOT_ANDROID)/armv7
else ifeq ($(TARGET_ARCH_ABI),arm64-v8a)
GSTREAMER_ROOT := $(GSTREAMER_ROOT_ANDROID)/arm64
else ifeq ($(TARGET_ARCH_ABI),x86)
GSTREAMER_ROOT := $(GSTREAMER_ROOT_ANDROID)/x86
else ifeq ($(TARGET_ARCH_ABI),x86_64)
GSTREAMER_ROOT := $(GSTREAMER_ROOT_ANDROID)/x86_64
else
$(error Target arch ABI not supported: $(TARGET_ARCH_ABI))
endif

GSTREAMER_NDK_BUILD_PATH := $(GSTREAMER_ROOT)/share/gst-android/ndk-build
include $(GSTREAMER_NDK_BUILD_PATH)/plugins.mk

# Lean static plugin set for send-only H.264 WebRTC on older Android devices.
# Verified against GStreamer 1.28.9 plugins.mk and arm64/lib/gio/modules (libgioopenssl.a).
GSTREAMER_PLUGINS := coreelements app videoparsersbad rtp rtpmanager webrtc nice dtls srtp
G_IO_MODULES := openssl
GSTREAMER_INCLUDE_FONTS := no
GSTREAMER_INCLUDE_CA_CERTIFICATES := no
GSTREAMER_EXTRA_DEPS := \
	gstreamer-webrtc-1.0 \
	gstreamer-sdp-1.0 \
	gstreamer-app-1.0 \
	gstreamer-rtp-1.0 \
	gstreamer-video-1.0 \
	gstreamer-base-1.0

# Gradle should pass GSTREAMER_JAVA_SRC_DIR=src/main/java and
# GSTREAMER_ASSETS_DIR=src/main/assets so gstreamer-1.0.mk generates
# org.freedesktop.gstreamer.GStreamer and gstreamer_android.c in the right tree.
include $(GSTREAMER_NDK_BUILD_PATH)/gstreamer-1.0.mk
