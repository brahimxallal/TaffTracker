#define _POSIX_C_SOURCE 200809L

#include <android/log.h>
#include <jni.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gst/gst.h>
#include <gst/app/gstappsrc.h>
#include <gst/rtp/gstrtpbuffer.h>
#include <gst/sdp/gstsdpmessage.h>
#include <gst/video/video.h>
#define GST_USE_UNSTABLE_API
#include <gst/webrtc/webrtc.h>

/*
 * Confidentiality rule:
 * NEVER log IP addresses, SDP text, ICE candidate lines, DTLS fingerprints,
 * tokens, raw GError messages (libnice/dtls may embed addresses), or video.
 * Log only element names, state names, GError domains, and numeric codes.
 */
#define LOG_TAG "TaffGstRtc"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

#define TAFF_APPSRC_MAX_BYTES ((guint64)(1024U * 1024U))
#define TAFF_APPSRC_MAX_BUFFERS ((guint64)2U)
#define TAFF_MAX_FRAME_BYTES ((jint)(1024 * 1024))
#define TAFF_MAX_SDP_BYTES ((jsize)65536)
#define TAFF_MAX_CANDIDATE_BYTES ((jsize)4096)
#define TAFF_MAX_BUS_DRAIN 64

static JavaVM *g_jvm = NULL;

typedef struct {
    atomic_int refcount;
    atomic_bool stopping;
    atomic_bool negotiation_started;
    atomic_bool media_allowed;

    pthread_mutex_t lock;

    jobject callback_ref;
    jmethodID mid_on_local_offer;
    jmethodID mid_on_local_candidate;
    jmethodID mid_on_peer_connected;
    jmethodID mid_on_rtp_mapped;
    jmethodID mid_on_keyframe_requested;
    jmethodID mid_on_error;

    GstElement *pipeline;
    GstElement *appsrc;
    GstElement *parse;
    GstElement *pay;
    GstElement *webrtc;
    GstPad *pay_src_pad;
    GstPad *parse_sink_pad;

    gulong rtp_probe_id;
    gulong fku_probe_id;
    gulong neg_handler_id;
    gulong ice_handler_id;
    gulong ice_state_handler_id;
    gulong conn_state_handler_id;
    /* Only the thread that pushes frames uses this. */
    bool awaiting_idr;
    atomic_uint_fast64_t pushed_frames;
    atomic_uint_fast64_t rtp_packets;

    bool last_rtp_valid;
    guint32 last_ssrc;
    guint32 last_rtp_ts;

    gint bitrate_hint_bps;
} TaffGstCtx;

typedef struct {
    TaffGstCtx *ctx;
    gchar *sdp_text;
} OfferSetData;

typedef struct {
    JNIEnv *env;
    bool did_attach;
} JniEnvScope;

static bool jni_env_acquire(JniEnvScope *scope) {
    scope->env = NULL;
    scope->did_attach = false;
    if (g_jvm == NULL) {
        return false;
    }
    jint status = (*g_jvm)->GetEnv(g_jvm, (void **)&scope->env, JNI_VERSION_1_6);
    if (status == JNI_OK) {
        return true;
    }
    if (status == JNI_EDETACHED) {
        JavaVMAttachArgs args;
        args.version = JNI_VERSION_1_6;
        args.name = "taff-gst-cb";
        args.group = NULL;
        if ((*g_jvm)->AttachCurrentThread(g_jvm, &scope->env, &args) == JNI_OK) {
            scope->did_attach = true;
            return true;
        }
        scope->env = NULL;
        return false;
    }
    scope->env = NULL;
    return false;
}

static void jni_env_release(JniEnvScope *scope) {
    if (scope->did_attach && g_jvm != NULL) {
        (*g_jvm)->DetachCurrentThread(g_jvm);
    }
    scope->env = NULL;
    scope->did_attach = false;
}

static void jni_clear_if_pending(JNIEnv *env, const char *cb_name) {
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        LOGE("kotlin callback threw exception: %s", cb_name);
    }
}

static TaffGstCtx *ctx_ref(TaffGstCtx *ctx) {
    if (ctx != NULL) {
        atomic_fetch_add_explicit(&ctx->refcount, 1, memory_order_relaxed);
    }
    return ctx;
}

static void ctx_unref(TaffGstCtx *ctx) {
    if (ctx == NULL) {
        return;
    }
    if (atomic_fetch_sub_explicit(&ctx->refcount, 1, memory_order_acq_rel) != 1) {
        return;
    }
    if (ctx->callback_ref != NULL) {
        JniEnvScope scope;
        if (jni_env_acquire(&scope)) {
            (*scope.env)->DeleteGlobalRef(scope.env, ctx->callback_ref);
            jni_env_release(&scope);
        } else {
            LOGW("could not acquire JNIEnv to delete callback GlobalRef");
        }
        ctx->callback_ref = NULL;
    }
    pthread_mutex_destroy(&ctx->lock);
    free(ctx);
}

static void ctx_unref_notify(gpointer data) {
    ctx_unref((TaffGstCtx *)data);
}

static void ctx_closure_notify(gpointer data, GClosure *closure) {
    (void)closure;
    ctx_unref((TaffGstCtx *)data);
}

static void offer_set_data_free(gpointer data) {
    OfferSetData *d = (OfferSetData *)data;
    if (d == NULL) {
        return;
    }
    if (d->sdp_text != NULL) {
        g_free(d->sdp_text);
        d->sdp_text = NULL;
    }
    if (d->ctx != NULL) {
        ctx_unref(d->ctx);
        d->ctx = NULL;
    }
    g_free(d);
}

static void call_on_error(TaffGstCtx *ctx, const char *redacted_msg) {
    if (ctx == NULL || redacted_msg == NULL ||
        atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return;
    }
    JniEnvScope scope;
    if (!jni_env_acquire(&scope)) {
        return;
    }
    jstring jmsg = (*scope.env)->NewStringUTF(scope.env, redacted_msg);
    if (jmsg != NULL) {
        (*scope.env)->CallVoidMethod(scope.env, ctx->callback_ref, ctx->mid_on_error, jmsg);
        jni_clear_if_pending(scope.env, "onError");
        (*scope.env)->DeleteLocalRef(scope.env, jmsg);
    } else {
        jni_clear_if_pending(scope.env, "onError-alloc");
    }
    jni_env_release(&scope);
}

static void call_on_local_offer(TaffGstCtx *ctx, const char *sdp_text) {
    if (ctx == NULL || sdp_text == NULL ||
        atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return;
    }
    JniEnvScope scope;
    if (!jni_env_acquire(&scope)) {
        return;
    }
    jstring jsdp = (*scope.env)->NewStringUTF(scope.env, sdp_text);
    if (jsdp != NULL) {
        (*scope.env)->CallVoidMethod(scope.env, ctx->callback_ref, ctx->mid_on_local_offer, jsdp);
        jni_clear_if_pending(scope.env, "onLocalOffer");
        (*scope.env)->DeleteLocalRef(scope.env, jsdp);
    } else {
        jni_clear_if_pending(scope.env, "onLocalOffer-alloc");
    }
    jni_env_release(&scope);
}

static void call_on_local_candidate(TaffGstCtx *ctx, guint mline_index, const char *candidate) {
    if (ctx == NULL || candidate == NULL || candidate[0] == '\0' ||
        atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return;
    }
    JniEnvScope scope;
    if (!jni_env_acquire(&scope)) {
        return;
    }
    jstring jcand = (*scope.env)->NewStringUTF(scope.env, candidate);
    if (jcand != NULL) {
        (*scope.env)->CallVoidMethod(
            scope.env, ctx->callback_ref, ctx->mid_on_local_candidate, (jint)mline_index, jcand);
        jni_clear_if_pending(scope.env, "onLocalCandidate");
        (*scope.env)->DeleteLocalRef(scope.env, jcand);
    } else {
        jni_clear_if_pending(scope.env, "onLocalCandidate-alloc");
    }
    jni_env_release(&scope);
}

static bool call_on_peer_connected(TaffGstCtx *ctx, const char *certificate_pem) {
    if (ctx == NULL || certificate_pem == NULL ||
        atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return false;
    }
    JniEnvScope scope;
    if (!jni_env_acquire(&scope)) {
        return false;
    }
    bool allowed = false;
    jstring jpem = (*scope.env)->NewStringUTF(scope.env, certificate_pem);
    if (jpem != NULL) {
        jboolean result = (*scope.env)->CallBooleanMethod(
            scope.env, ctx->callback_ref, ctx->mid_on_peer_connected, jpem);
        allowed = !(*scope.env)->ExceptionCheck(scope.env) && result == JNI_TRUE;
        jni_clear_if_pending(scope.env, "onPeerConnected");
        (*scope.env)->DeleteLocalRef(scope.env, jpem);
    } else {
        jni_clear_if_pending(scope.env, "onPeerConnected-alloc");
    }
    jni_env_release(&scope);
    return allowed;
}

static void call_on_rtp_mapped(TaffGstCtx *ctx, jlong ssrc_u32, jlong rtp_ts_u32, jlong pts_ns) {
    if (ctx == NULL || atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return;
    }
    JniEnvScope scope;
    if (!jni_env_acquire(&scope)) {
        return;
    }
    (*scope.env)->CallVoidMethod(
        scope.env, ctx->callback_ref, ctx->mid_on_rtp_mapped, ssrc_u32, rtp_ts_u32, pts_ns);
    jni_clear_if_pending(scope.env, "onRtpMapped");
    jni_env_release(&scope);
}

static void call_on_keyframe_requested(TaffGstCtx *ctx) {
    if (ctx == NULL || atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return;
    }
    JniEnvScope scope;
    if (!jni_env_acquire(&scope)) {
        return;
    }
    (*scope.env)->CallVoidMethod(scope.env, ctx->callback_ref, ctx->mid_on_keyframe_requested);
    jni_clear_if_pending(scope.env, "onKeyframeRequested");
    jni_env_release(&scope);
}

static void drain_bus(TaffGstCtx *ctx) {
    if (ctx == NULL || atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return;
    }
    GstElement *pipeline = NULL;
    pthread_mutex_lock(&ctx->lock);
    if (ctx->pipeline != NULL) {
        pipeline = GST_ELEMENT(gst_object_ref(ctx->pipeline));
    }
    pthread_mutex_unlock(&ctx->lock);
    if (pipeline == NULL) {
        return;
    }

    GstBus *bus = gst_element_get_bus(pipeline);
    if (bus != NULL) {
        GstMessage *msg = NULL;
        int drained = 0;
        while (drained < TAFF_MAX_BUS_DRAIN && (msg = gst_bus_pop(bus)) != NULL) {
            drained++;
            GstMessageType type = GST_MESSAGE_TYPE(msg);
            const char *src_name =
                (msg->src != NULL && GST_OBJECT_NAME(msg->src) != NULL)
                    ? GST_OBJECT_NAME(msg->src)
                    : "unknown";
            if (type == GST_MESSAGE_ERROR) {
                GError *err = NULL;
                gst_message_parse_error(msg, &err, NULL);
                const char *domain =
                    (err != NULL && err->domain != 0) ? g_quark_to_string(err->domain) : "unknown";
                int code = (err != NULL) ? err->code : -1;
                char redacted[160];
                snprintf(redacted, sizeof(redacted),
                         "gst error element=%.40s domain=%.48s code=%d",
                         src_name, domain, code);
                if (err != NULL) {
                    g_error_free(err);
                }
                LOGE("%s", redacted);
                call_on_error(ctx, redacted);
            } else if (type == GST_MESSAGE_WARNING) {
                GError *err = NULL;
                gst_message_parse_warning(msg, &err, NULL);
                const char *domain =
                    (err != NULL && err->domain != 0) ? g_quark_to_string(err->domain) : "unknown";
                int code = (err != NULL) ? err->code : -1;
                LOGW("gst warning element=%.40s domain=%.48s code=%d", src_name, domain, code);
                if (err != NULL) {
                    g_error_free(err);
                }
            } else if (type == GST_MESSAGE_STATE_CHANGED && msg->src == GST_OBJECT(pipeline)) {
                GstState old_s = GST_STATE_VOID_PENDING;
                GstState new_s = GST_STATE_VOID_PENDING;
                GstState pending_s = GST_STATE_VOID_PENDING;
                gst_message_parse_state_changed(msg, &old_s, &new_s, &pending_s);
                LOGI("pipeline state %s -> %s",
                     gst_element_state_get_name(old_s),
                     gst_element_state_get_name(new_s));
            }
            gst_message_unref(msg);
        }
        gst_object_unref(bus);
    }
    gst_object_unref(pipeline);
}

static void inspect_rtp_buffer(TaffGstCtx *ctx, GstBuffer *buf) {
    GstRTPBuffer rtp = GST_RTP_BUFFER_INIT;
    if (!gst_rtp_buffer_map(buf, GST_MAP_READ, &rtp)) {
        return;
    }
    guint32 ssrc = gst_rtp_buffer_get_ssrc(&rtp);
    guint32 rtp_ts = gst_rtp_buffer_get_timestamp(&rtp);
    gst_rtp_buffer_unmap(&rtp);

    GstClockTime pts = GST_BUFFER_PTS(buf);
    if (!GST_CLOCK_TIME_IS_VALID(pts)) {
        return;
    }

    bool emit = false;
    pthread_mutex_lock(&ctx->lock);
    if (!atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        if (!ctx->last_rtp_valid || ctx->last_ssrc != ssrc || ctx->last_rtp_ts != rtp_ts) {
            ctx->last_rtp_valid = true;
            ctx->last_ssrc = ssrc;
            ctx->last_rtp_ts = rtp_ts;
            emit = true;
        }
    }
    pthread_mutex_unlock(&ctx->lock);

    if (emit) {
        call_on_rtp_mapped(ctx, (jlong)(uint64_t)ssrc, (jlong)(uint64_t)rtp_ts, (jlong)pts);
    }
    uint64_t n = atomic_fetch_add_explicit(&ctx->rtp_packets, 1, memory_order_relaxed) + 1;
    if (n == 1 || n == 30 || n == 90) {
        LOGI("rtph264pay emitted rtp packet #%llu (pts_ns=%llu)",
             (unsigned long long)n, (unsigned long long)pts);
    }
}

static gboolean rtp_list_foreach_cb(GstBuffer **buffer, guint idx, gpointer user_data) {
    (void)idx;
    TaffGstCtx *ctx = (TaffGstCtx *)user_data;
    if (atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return FALSE;
    }
    if (buffer != NULL && *buffer != NULL) {
        inspect_rtp_buffer(ctx, *buffer);
    }
    return TRUE;
}

static GstPadProbeReturn rtp_pad_probe_cb(GstPad *pad, GstPadProbeInfo *info, gpointer user_data) {
    (void)pad;
    TaffGstCtx *ctx = (TaffGstCtx *)user_data;
    /* First of all: a pipeline that stops must not let a picture out either. */
    if (!atomic_load_explicit(&ctx->media_allowed, memory_order_acquire)) {
        return GST_PAD_PROBE_DROP;
    }
    if (atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return GST_PAD_PROBE_OK;
    }
    GstPadProbeType type = GST_PAD_PROBE_INFO_TYPE(info);
    if ((type & GST_PAD_PROBE_TYPE_BUFFER) != 0) {
        GstBuffer *buf = GST_PAD_PROBE_INFO_BUFFER(info);
        if (buf != NULL) {
            inspect_rtp_buffer(ctx, buf);
        }
    } else if ((type & GST_PAD_PROBE_TYPE_BUFFER_LIST) != 0) {
        GstBufferList *list = GST_PAD_PROBE_INFO_BUFFER_LIST(info);
        if (list != NULL) {
            gst_buffer_list_foreach(list, rtp_list_foreach_cb, ctx);
        }
    }
    return GST_PAD_PROBE_OK;
}

static GstPadProbeReturn force_key_unit_probe_cb(
    GstPad *pad, GstPadProbeInfo *info, gpointer user_data) {
    (void)pad;
    TaffGstCtx *ctx = (TaffGstCtx *)user_data;
    if (atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return GST_PAD_PROBE_OK;
    }
    GstEvent *ev = GST_PAD_PROBE_INFO_EVENT(info);
    if (ev != NULL && GST_EVENT_TYPE(ev) == GST_EVENT_CUSTOM_UPSTREAM) {
        const GstStructure *st = gst_event_get_structure(ev);
        bool is_fku = gst_video_event_is_force_key_unit(ev) ||
                      (st != NULL && gst_structure_has_name(st, "GstForceKeyUnit"));
        if (is_fku) {
            call_on_keyframe_requested(ctx);
        }
    }
    return GST_PAD_PROBE_OK;
}

static void on_local_description_set_cb(GstPromise *promise, gpointer user_data) {
    OfferSetData *data = (OfferSetData *)user_data;
    GstPromiseResult res = gst_promise_wait(promise);

    if (data != NULL && data->ctx != NULL &&
        !atomic_load_explicit(&data->ctx->stopping, memory_order_acquire)) {
        if (res == GST_PROMISE_RESULT_REPLIED && data->sdp_text != NULL) {
            call_on_local_offer(data->ctx, data->sdp_text);
        } else {
            LOGE("set-local-description promise result=%d", (int)res);
            call_on_error(data->ctx, "webrtcbin set-local-description failed");
        }
    }
    /* Release caller's promise ref last so GDestroyNotify cannot free user_data early. */
    gst_promise_unref(promise);
}

static void on_remote_description_set_cb(GstPromise *promise, gpointer user_data) {
    TaffGstCtx *ctx = (TaffGstCtx *)user_data;
    GstPromiseResult res = gst_promise_wait(promise);

    if (ctx != NULL && !atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        if (res != GST_PROMISE_RESULT_REPLIED) {
            LOGE("set-remote-description promise result=%d", (int)res);
            call_on_error(ctx, "webrtcbin set-remote-description failed");
        }
    }
    /* Release caller's promise ref last so GDestroyNotify cannot unref ctx early. */
    gst_promise_unref(promise);
}

static void on_offer_created_cb(GstPromise *promise, gpointer user_data) {
    TaffGstCtx *ctx = (TaffGstCtx *)user_data;
    GstPromiseResult res = gst_promise_wait(promise);
    GstWebRTCSessionDescription *offer = NULL;
    gchar *sdp_text = NULL;
    GstElement *rtc = NULL;

    if (res != GST_PROMISE_RESULT_REPLIED) {
        if (ctx != NULL && !atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
            LOGE("create-offer promise result=%d", (int)res);
            call_on_error(ctx, "webrtcbin create-offer failed");
        }
        goto out;
    }

    const GstStructure *reply = gst_promise_get_reply(promise);
    if (reply != NULL) {
        gst_structure_get(reply, "offer", GST_TYPE_WEBRTC_SESSION_DESCRIPTION, &offer, NULL);
    }

    if (ctx == NULL || atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        goto out;
    }
    if (offer == NULL || offer->sdp == NULL) {
        LOGE("create-offer returned empty offer");
        call_on_error(ctx, "webrtcbin create-offer returned empty description");
        goto out;
    }

    sdp_text = gst_sdp_message_as_text(offer->sdp);
    if (sdp_text == NULL) {
        LOGE("failed to serialize local offer");
        call_on_error(ctx, "failed to serialize local sdp offer");
        goto out;
    }

    pthread_mutex_lock(&ctx->lock);
    if (ctx->webrtc != NULL && !atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        rtc = GST_ELEMENT(gst_object_ref(ctx->webrtc));
    }
    pthread_mutex_unlock(&ctx->lock);
    if (rtc == NULL) {
        goto out;
    }

    OfferSetData *set_data = g_new0(OfferSetData, 1);
    set_data->ctx = ctx_ref(ctx);
    set_data->sdp_text = sdp_text;
    sdp_text = NULL; /* Ownership transferred to set_data / offer_set_data_free. */

    GstPromise *local_promise = gst_promise_new_with_change_func(
        on_local_description_set_cb, set_data, offer_set_data_free);
    g_signal_emit_by_name(rtc, "set-local-description", offer, local_promise);

out:
    if (sdp_text != NULL) {
        g_free(sdp_text);
    }
    if (offer != NULL) {
        gst_webrtc_session_description_free(offer);
    }
    if (rtc != NULL) {
        gst_object_unref(rtc);
    }
    /* Release caller's promise ref last so GDestroyNotify cannot unref ctx early. */
    gst_promise_unref(promise);
}

static void on_negotiation_needed_cb(GstElement *rtc, gpointer user_data) {
    TaffGstCtx *ctx = (TaffGstCtx *)user_data;
    if (ctx == NULL || atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return;
    }
    bool already_started = atomic_exchange_explicit(
        &ctx->negotiation_started, true, memory_order_acq_rel);
    if (already_started) {
        return;
    }
    GstPromise *promise = gst_promise_new_with_change_func(
        on_offer_created_cb, ctx_ref(ctx), ctx_unref_notify);
    g_signal_emit_by_name(rtc, "create-offer", NULL, promise);
}

static void on_ice_candidate_cb(
    GstElement *rtc, guint mline_index, gchar *candidate, gpointer user_data) {
    (void)rtc;
    TaffGstCtx *ctx = (TaffGstCtx *)user_data;
    if (ctx == NULL || candidate == NULL || candidate[0] == '\0' ||
        atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return;
    }
    call_on_local_candidate(ctx, mline_index, candidate);
}

static void on_ice_state_notify_cb(GObject *obj, GParamSpec *pspec, gpointer user_data) {
    (void)pspec;
    TaffGstCtx *ctx = (TaffGstCtx *)user_data;
    if (ctx == NULL || atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return;
    }
    gint state = 0;
    g_object_get(obj, "ice-connection-state", &state, NULL);
    LOGI("webrtc ice-connection-state=%d", (int)state);
}

/* The certificate that the peer used in the DTLS handshake, or NULL. Free with g_free. */
static gchar *peer_certificate_pem(GstElement *rtc) {
    GstWebRTCRTPTransceiver *transceiver = NULL;
    GstWebRTCRTPSender *sender = NULL;
    GstWebRTCDTLSTransport *transport = NULL;
    gchar *pem = NULL;
    g_signal_emit_by_name(rtc, "get-transceiver", (gint)0, &transceiver);
    if (transceiver != NULL) {
        g_object_get(transceiver, "sender", &sender, NULL);
        g_object_unref(transceiver);
    }
    if (sender != NULL) {
        g_object_get(sender, "transport", &transport, NULL);
        g_object_unref(sender);
    }
    if (transport != NULL) {
        g_object_get(transport, "remote-certificate", &pem, NULL);
        g_object_unref(transport);
    }
    return pem;
}

static void on_conn_state_notify_cb(GObject *obj, GParamSpec *pspec, gpointer user_data) {
    (void)pspec;
    TaffGstCtx *ctx = (TaffGstCtx *)user_data;
    if (ctx == NULL || atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return;
    }
    gint state = 0;
    g_object_get(obj, "connection-state", &state, NULL);
    LOGI("webrtc connection-state=%d", (int)state);
    if (state != GST_WEBRTC_PEER_CONNECTION_STATE_CONNECTED) {
        return;
    }
    /*
     * webrtcbin compares the peer's certificate with the fingerprint in the remote SDP only before it
     * receives media. This peer only sends, so the gate in rtp_pad_probe_cb waits for our own check.
     */
    gchar *pem = peer_certificate_pem(GST_ELEMENT(obj));
    bool allowed = call_on_peer_connected(ctx, pem != NULL ? pem : "");
    g_free(pem);
    atomic_store_explicit(&ctx->media_allowed, allowed, memory_order_release);
    if (allowed) {
        call_on_keyframe_requested(ctx);
    }
}

/*
 * Once media flows, webrtcbin puts a clocksync in front of its RTP session. It holds every packet
 * until the pipeline clock reaches the packet's PTS. The PTS starts with the first picture, which
 * can be earlier than the pipeline, and that lead would then delay the whole session.
 */
static void on_deep_element_added_cb(
    GstBin *bin, GstBin *sub_bin, GstElement *element, gpointer user_data) {
    (void)bin;
    (void)sub_bin;
    (void)user_data;
    GstElementFactory *factory = gst_element_get_factory(element);
    if (factory != NULL && g_strcmp0(GST_OBJECT_NAME(factory), "clocksync") == 0) {
        g_object_set(element, "sync", FALSE, NULL);
    }
}

static void disable_ice_tcp(GstElement *rtc) {
    GObject *ice = NULL;
    g_object_get(rtc, "ice-agent", &ice, NULL);
    if (ice == NULL) {
        LOGW("webrtcbin ice-agent unavailable");
        return;
    }
    GParamSpec *pspec = g_object_class_find_property(G_OBJECT_GET_CLASS(ice), "ice-tcp");
    if (pspec != NULL) {
        g_object_set(ice, "ice-tcp", FALSE, NULL);
        LOGI("disabled ice-tcp on webrtcbin ice-agent");
    } else {
        LOGW("ice-agent has no ice-tcp property");
    }
    g_object_unref(ice);
}

static void teardown_ctx_pipeline(TaffGstCtx *ctx) {
    atomic_store_explicit(&ctx->stopping, true, memory_order_release);

    GstElement *pipeline = NULL;
    GstElement *appsrc = NULL;
    GstElement *parse = NULL;
    GstElement *pay = NULL;
    GstElement *webrtc = NULL;
    GstPad *pay_src_pad = NULL;
    GstPad *parse_sink_pad = NULL;
    gulong rtp_probe_id = 0;
    gulong fku_probe_id = 0;
    gulong neg_handler_id = 0;
    gulong ice_handler_id = 0;
    gulong ice_state_handler_id = 0;
    gulong conn_state_handler_id = 0;

    pthread_mutex_lock(&ctx->lock);
    pipeline = ctx->pipeline;
    ctx->pipeline = NULL;
    appsrc = ctx->appsrc;
    ctx->appsrc = NULL;
    parse = ctx->parse;
    ctx->parse = NULL;
    pay = ctx->pay;
    ctx->pay = NULL;
    webrtc = ctx->webrtc;
    ctx->webrtc = NULL;
    pay_src_pad = ctx->pay_src_pad;
    ctx->pay_src_pad = NULL;
    parse_sink_pad = ctx->parse_sink_pad;
    ctx->parse_sink_pad = NULL;
    rtp_probe_id = ctx->rtp_probe_id;
    ctx->rtp_probe_id = 0;
    fku_probe_id = ctx->fku_probe_id;
    ctx->fku_probe_id = 0;
    neg_handler_id = ctx->neg_handler_id;
    ctx->neg_handler_id = 0;
    ice_handler_id = ctx->ice_handler_id;
    ctx->ice_handler_id = 0;
    ice_state_handler_id = ctx->ice_state_handler_id;
    ctx->ice_state_handler_id = 0;
    conn_state_handler_id = ctx->conn_state_handler_id;
    ctx->conn_state_handler_id = 0;
    pthread_mutex_unlock(&ctx->lock);

    if (webrtc != NULL) {
        if (neg_handler_id != 0) {
            g_signal_handler_disconnect(webrtc, neg_handler_id);
        }
        if (ice_handler_id != 0) {
            g_signal_handler_disconnect(webrtc, ice_handler_id);
        }
        if (ice_state_handler_id != 0) {
            g_signal_handler_disconnect(webrtc, ice_state_handler_id);
        }
        if (conn_state_handler_id != 0) {
            g_signal_handler_disconnect(webrtc, conn_state_handler_id);
        }
    }
    if (parse_sink_pad != NULL && fku_probe_id != 0) {
        gst_pad_remove_probe(parse_sink_pad, fku_probe_id);
    }

    if (pipeline != NULL) {
        (void)gst_element_set_state(pipeline, GST_STATE_NULL);
    }

    /* Only now: without this probe nothing holds the pictures back. */
    if (pay_src_pad != NULL && rtp_probe_id != 0) {
        gst_pad_remove_probe(pay_src_pad, rtp_probe_id);
    }
    if (pay_src_pad != NULL) {
        gst_object_unref(pay_src_pad);
    }
    if (parse_sink_pad != NULL) {
        gst_object_unref(parse_sink_pad);
    }
    if (appsrc != NULL) {
        gst_object_unref(appsrc);
    }
    if (parse != NULL) {
        gst_object_unref(parse);
    }
    if (pay != NULL) {
        gst_object_unref(pay);
    }
    if (webrtc != NULL) {
        gst_object_unref(webrtc);
    }
    if (pipeline != NULL) {
        gst_object_unref(pipeline);
    }
}

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *reserved) {
    (void)reserved;
    g_jvm = vm;
    return JNI_VERSION_1_6;
}

JNIEXPORT jlong JNICALL Java_com_tafftracker_taffcam_RtcGstBridge_nativeCreate(
    JNIEnv *env, jobject thiz, jobject callback, jint bitrate_hint_bps) {
    (void)thiz;
    if (callback == NULL) {
        LOGE("nativeCreate rejected null callback");
        return 0;
    }
    if (!gst_is_initialized()) {
        LOGE("gstreamer is not initialized");
        return 0;
    }

    TaffGstCtx *ctx = (TaffGstCtx *)calloc(1, sizeof(TaffGstCtx));
    if (ctx == NULL) {
        return 0;
    }
    atomic_init(&ctx->refcount, 1);
    atomic_init(&ctx->stopping, false);
    atomic_init(&ctx->negotiation_started, false);
    atomic_init(&ctx->media_allowed, false);
    atomic_init(&ctx->pushed_frames, 0);
    atomic_init(&ctx->rtp_packets, 0);
    if (pthread_mutex_init(&ctx->lock, NULL) != 0) {
        free(ctx);
        return 0;
    }
    ctx->bitrate_hint_bps = (bitrate_hint_bps > 0) ? bitrate_hint_bps : 0;

    ctx->callback_ref = (*env)->NewGlobalRef(env, callback);
    if (ctx->callback_ref == NULL) {
        ctx_unref(ctx);
        return 0;
    }

    jclass cb_cls = (*env)->GetObjectClass(env, callback);
    if (cb_cls == NULL) {
        jni_clear_if_pending(env, "GetObjectClass");
        ctx_unref(ctx);
        return 0;
    }
    ctx->mid_on_local_offer = (*env)->GetMethodID(env, cb_cls, "onLocalOffer", "(Ljava/lang/String;)V");
    ctx->mid_on_local_candidate =
        (*env)->GetMethodID(env, cb_cls, "onLocalCandidate", "(ILjava/lang/String;)V");
    ctx->mid_on_peer_connected =
        (*env)->GetMethodID(env, cb_cls, "onPeerConnected", "(Ljava/lang/String;)Z");
    ctx->mid_on_rtp_mapped = (*env)->GetMethodID(env, cb_cls, "onRtpMapped", "(JJJ)V");
    ctx->mid_on_keyframe_requested = (*env)->GetMethodID(env, cb_cls, "onKeyframeRequested", "()V");
    ctx->mid_on_error = (*env)->GetMethodID(env, cb_cls, "onError", "(Ljava/lang/String;)V");
    (*env)->DeleteLocalRef(env, cb_cls);

    if (ctx->mid_on_local_offer == NULL || ctx->mid_on_local_candidate == NULL ||
        ctx->mid_on_peer_connected == NULL || ctx->mid_on_rtp_mapped == NULL ||
        ctx->mid_on_keyframe_requested == NULL || ctx->mid_on_error == NULL) {
        jni_clear_if_pending(env, "GetMethodID");
        LOGE("missing required callback method on bridge adapter");
        ctx_unref(ctx);
        return 0;
    }

    GstElement *pipeline = gst_pipeline_new("taff-rtc-send");
    GstElement *src = gst_element_factory_make("appsrc", "src");
    GstElement *parse = gst_element_factory_make("h264parse", "parse");
    GstElement *pay = gst_element_factory_make("rtph264pay", "pay");
    GstElement *rtpcaps = gst_element_factory_make("capsfilter", "rtpcaps");
    GstElement *rtc = gst_element_factory_make("webrtcbin", "rtc");

    if (pipeline == NULL || src == NULL || parse == NULL || pay == NULL ||
        rtpcaps == NULL || rtc == NULL) {
        LOGE("failed to create pipeline elements");
        if (src != NULL) gst_object_unref(src);
        if (parse != NULL) gst_object_unref(parse);
        if (pay != NULL) gst_object_unref(pay);
        if (rtpcaps != NULL) gst_object_unref(rtpcaps);
        if (rtc != NULL) gst_object_unref(rtc);
        if (pipeline != NULL) gst_object_unref(pipeline);
        ctx_unref(ctx);
        return 0;
    }

    GstCaps *src_caps = gst_caps_new_simple(
        "video/x-h264",
        "stream-format", G_TYPE_STRING, "byte-stream",
        "alignment", G_TYPE_STRING, "au",
        NULL);
    g_object_set(
        src,
        "is-live", TRUE,
        "format", GST_FORMAT_TIME,
        "do-timestamp", FALSE,
        "stream-type", GST_APP_STREAM_TYPE_STREAM,
        "block", FALSE,
        "emit-signals", FALSE,
        "max-bytes", TAFF_APPSRC_MAX_BYTES,
        "caps", src_caps,
        NULL);
    gst_caps_unref(src_caps);

    GParamSpec *max_buf_spec = g_object_class_find_property(G_OBJECT_GET_CLASS(src), "max-buffers");
    if (max_buf_spec != NULL && G_PARAM_SPEC_VALUE_TYPE(max_buf_spec) == G_TYPE_UINT64) {
        g_object_set(src, "max-buffers", TAFF_APPSRC_MAX_BUFFERS, NULL);
    }

    g_object_set(parse, "config-interval", (gint)-1, NULL);

    g_object_set(
        pay,
        "config-interval", (gint)-1,
        "mtu", (guint)1200,
        "pt", (guint)96,
        NULL);
    gst_util_set_object_arg(G_OBJECT(pay), "aggregate-mode", "zero-latency");

    GstCaps *rtp_caps = gst_caps_new_simple(
        "application/x-rtp",
        "media", G_TYPE_STRING, "video",
        "encoding-name", G_TYPE_STRING, "H264",
        "payload", G_TYPE_INT, 96,
        "clock-rate", G_TYPE_INT, 90000,
        "packetization-mode", G_TYPE_STRING, "1",
        NULL);
    g_object_set(rtpcaps, "caps", rtp_caps, NULL);
    gst_caps_unref(rtp_caps);

    /* Zero external STUN/TURN servers; disable ICE-TCP (UDP only). */
    gst_util_set_object_arg(G_OBJECT(rtc), "bundle-policy", "max-bundle");
    disable_ice_tcp(rtc);
    g_signal_connect(rtc, "deep-element-added", G_CALLBACK(on_deep_element_added_cb), NULL);

    gst_bin_add_many(GST_BIN(pipeline), src, parse, pay, rtpcaps, rtc, NULL);
    /* Bin now owns initial refs; keep dedicated refs in ctx for safe concurrent access. */
    ctx->pipeline = pipeline;
    ctx->appsrc = GST_ELEMENT(gst_object_ref(src));
    ctx->parse = GST_ELEMENT(gst_object_ref(parse));
    ctx->pay = GST_ELEMENT(gst_object_ref(pay));
    ctx->webrtc = GST_ELEMENT(gst_object_ref(rtc));

    if (!gst_element_link_many(src, parse, pay, rtpcaps, NULL)) {
        LOGE("failed to link src -> parse -> pay -> rtpcaps");
        teardown_ctx_pipeline(ctx);
        ctx_unref(ctx);
        return 0;
    }

    GstPad *rtpcaps_src = gst_element_get_static_pad(rtpcaps, "src");
    GstPad *rtc_sink = gst_element_request_pad_simple(rtc, "sink_%u");
    if (rtpcaps_src == NULL || rtc_sink == NULL ||
        gst_pad_link(rtpcaps_src, rtc_sink) != GST_PAD_LINK_OK) {
        LOGE("failed to link rtpcaps -> webrtcbin");
        if (rtpcaps_src != NULL) gst_object_unref(rtpcaps_src);
        if (rtc_sink != NULL) gst_object_unref(rtc_sink);
        teardown_ctx_pipeline(ctx);
        ctx_unref(ctx);
        return 0;
    }
    gst_object_unref(rtpcaps_src);
    gst_object_unref(rtc_sink);

    GstWebRTCRTPTransceiver *transceiver = NULL;
    g_signal_emit_by_name(rtc, "get-transceiver", (gint)0, &transceiver);
    if (transceiver == NULL) {
        LOGE("webrtcbin transceiver 0 unavailable");
        teardown_ctx_pipeline(ctx);
        ctx_unref(ctx);
        return 0;
    }
    /* do-nack: a packet the PC misses is sent again, so it does not wait for the next key frame. */
    g_object_set(
        transceiver,
        "direction", GST_WEBRTC_RTP_TRANSCEIVER_DIRECTION_SENDONLY,
        "do-nack", TRUE,
        NULL);
    g_object_unref(transceiver);

    ctx->pay_src_pad = gst_element_get_static_pad(pay, "src");
    ctx->parse_sink_pad = gst_element_get_static_pad(parse, "sink");
    if (ctx->pay_src_pad == NULL || ctx->parse_sink_pad == NULL) {
        LOGE("failed to obtain probe pads");
        teardown_ctx_pipeline(ctx);
        ctx_unref(ctx);
        return 0;
    }

    ctx->rtp_probe_id = gst_pad_add_probe(
        ctx->pay_src_pad,
        (GstPadProbeType)(GST_PAD_PROBE_TYPE_BUFFER | GST_PAD_PROBE_TYPE_BUFFER_LIST),
        rtp_pad_probe_cb,
        ctx_ref(ctx),
        ctx_unref_notify);
    ctx->fku_probe_id = gst_pad_add_probe(
        ctx->parse_sink_pad,
        GST_PAD_PROBE_TYPE_EVENT_UPSTREAM,
        force_key_unit_probe_cb,
        ctx_ref(ctx),
        ctx_unref_notify);

    ctx->neg_handler_id = g_signal_connect_data(
        rtc,
        "on-negotiation-needed",
        G_CALLBACK(on_negotiation_needed_cb),
        ctx_ref(ctx),
        ctx_closure_notify,
        (GConnectFlags)0);
    ctx->ice_handler_id = g_signal_connect_data(
        rtc,
        "on-ice-candidate",
        G_CALLBACK(on_ice_candidate_cb),
        ctx_ref(ctx),
        ctx_closure_notify,
        (GConnectFlags)0);
    ctx->ice_state_handler_id = g_signal_connect_data(
        rtc,
        "notify::ice-connection-state",
        G_CALLBACK(on_ice_state_notify_cb),
        ctx_ref(ctx),
        ctx_closure_notify,
        (GConnectFlags)0);
    ctx->conn_state_handler_id = g_signal_connect_data(
        rtc,
        "notify::connection-state",
        G_CALLBACK(on_conn_state_notify_cb),
        ctx_ref(ctx),
        ctx_closure_notify,
        (GConnectFlags)0);

    LOGI("created send-only webrtc pipeline");
    return (jlong)(uintptr_t)ctx;
}

JNIEXPORT jboolean JNICALL Java_com_tafftracker_taffcam_RtcGstBridge_nativeStart(
    JNIEnv *env, jobject thiz, jlong handle) {
    (void)env;
    (void)thiz;
    TaffGstCtx *ctx = (TaffGstCtx *)(uintptr_t)handle;
    if (ctx == NULL || atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return JNI_FALSE;
    }

    GstElement *pipeline = NULL;
    pthread_mutex_lock(&ctx->lock);
    if (ctx->pipeline != NULL) {
        pipeline = GST_ELEMENT(gst_object_ref(ctx->pipeline));
    }
    pthread_mutex_unlock(&ctx->lock);
    if (pipeline == NULL) {
        return JNI_FALSE;
    }

    GstStateChangeReturn ret = gst_element_set_state(pipeline, GST_STATE_PLAYING);
    gst_object_unref(pipeline);
    drain_bus(ctx);
    if (ret == GST_STATE_CHANGE_FAILURE) {
        LOGE("pipeline failed to enter PLAYING");
        return JNI_FALSE;
    }
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL Java_com_tafftracker_taffcam_RtcGstBridge_nativePushFrame(
    JNIEnv *env,
    jobject thiz,
    jlong handle,
    jbyteArray annex_b,
    jint offset,
    jint length,
    jlong pts_ns,
    jboolean is_key_frame) {
    (void)thiz;
    TaffGstCtx *ctx = (TaffGstCtx *)(uintptr_t)handle;
    if (ctx == NULL || annex_b == NULL || offset < 0 || length <= 0 ||
        length > TAFF_MAX_FRAME_BYTES || pts_ns < 0 ||
        atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return JNI_FALSE;
    }

    jsize arr_len = (*env)->GetArrayLength(env, annex_b);
    if (offset > arr_len || length > arr_len - offset) {
        return JNI_FALSE;
    }

    drain_bus(ctx);

    GstBuffer *buf = gst_buffer_new_allocate(NULL, (gsize)length, NULL);
    if (buf == NULL) {
        return JNI_FALSE;
    }

    GstMapInfo map;
    if (!gst_buffer_map(buf, &map, GST_MAP_WRITE)) {
        gst_buffer_unref(buf);
        return JNI_FALSE;
    }
    (*env)->GetByteArrayRegion(env, annex_b, offset, length, (jbyte *)map.data);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        gst_buffer_unmap(buf, &map);
        gst_buffer_unref(buf);
        return JNI_FALSE;
    }
    gst_buffer_unmap(buf, &map);

    GST_BUFFER_PTS(buf) = (GstClockTime)pts_ns;
    GST_BUFFER_DTS(buf) = GST_CLOCK_TIME_NONE;
    if (is_key_frame == JNI_TRUE) {
        GST_BUFFER_FLAG_UNSET(buf, GST_BUFFER_FLAG_DELTA_UNIT);
    } else {
        GST_BUFFER_FLAG_SET(buf, GST_BUFFER_FLAG_DELTA_UNIT);
    }

    GstElement *src = NULL;
    pthread_mutex_lock(&ctx->lock);
    if (ctx->appsrc != NULL && !atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        src = GST_ELEMENT(gst_object_ref(ctx->appsrc));
    }
    pthread_mutex_unlock(&ctx->lock);
    if (src == NULL) {
        gst_buffer_unref(buf);
        return JNI_FALSE;
    }

    /*
     * appsrc takes every frame, whatever its limits say, so frames would pile up while the network is
     * blocked. A dropped frame leaves no gap in the RTP sequence that the PC could see. That is why
     * nothing may follow it before the next IDR.
     */
    if (gst_app_src_get_current_level_buffers(GST_APP_SRC(src)) >= TAFF_APPSRC_MAX_BUFFERS) {
        ctx->awaiting_idr = true;
    } else if (is_key_frame == JNI_TRUE) {
        ctx->awaiting_idr = false;
    }
    if (ctx->awaiting_idr) {
        gst_object_unref(src);
        gst_buffer_unref(buf);
        return JNI_FALSE;
    }

    GstFlowReturn ret = gst_app_src_push_buffer(GST_APP_SRC(src), buf);
    gst_object_unref(src);
    if (ret != GST_FLOW_OK) {
        if (!atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
            LOGW("appsrc push returned flow=%d", (int)ret);
        }
        return JNI_FALSE;
    }
    uint64_t pn = atomic_fetch_add_explicit(&ctx->pushed_frames, 1, memory_order_relaxed) + 1;
    if (pn == 1 || pn == 30 || pn == 90) {
        LOGI("appsrc pushed frame #%llu (len=%d idr=%d pts_ns=%lld)",
             (unsigned long long)pn, (int)length, (int)(is_key_frame == JNI_TRUE), (long long)pts_ns);
    }
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL Java_com_tafftracker_taffcam_RtcGstBridge_nativeSetRemoteAnswer(
    JNIEnv *env, jobject thiz, jlong handle, jstring sdp_text) {
    (void)thiz;
    TaffGstCtx *ctx = (TaffGstCtx *)(uintptr_t)handle;
    if (ctx == NULL || sdp_text == NULL ||
        atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return JNI_FALSE;
    }

    jsize utf_len = (*env)->GetStringUTFLength(env, sdp_text);
    if (utf_len <= 0 || utf_len > TAFF_MAX_SDP_BYTES) {
        LOGE("remote sdp answer rejected due to length=%d", (int)utf_len);
        return JNI_FALSE;
    }

    const char *utf8 = (*env)->GetStringUTFChars(env, sdp_text, NULL);
    if (utf8 == NULL) {
        jni_clear_if_pending(env, "GetStringUTFChars-sdp");
        return JNI_FALSE;
    }

    GstSDPMessage *sdp = NULL;
    if (gst_sdp_message_new(&sdp) != GST_SDP_OK || sdp == NULL) {
        (*env)->ReleaseStringUTFChars(env, sdp_text, utf8);
        return JNI_FALSE;
    }
    GstSDPResult parse_res =
        gst_sdp_message_parse_buffer((const guint8 *)utf8, (guint)utf_len, sdp);
    (*env)->ReleaseStringUTFChars(env, sdp_text, utf8);
    if (parse_res != GST_SDP_OK) {
        gst_sdp_message_free(sdp);
        LOGE("failed to parse remote sdp answer result=%d", (int)parse_res);
        return JNI_FALSE;
    }

    GstWebRTCSessionDescription *answer =
        gst_webrtc_session_description_new(GST_WEBRTC_SDP_TYPE_ANSWER, sdp);
    if (answer == NULL) {
        gst_sdp_message_free(sdp);
        return JNI_FALSE;
    }

    GstElement *rtc = NULL;
    pthread_mutex_lock(&ctx->lock);
    if (ctx->webrtc != NULL && !atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        rtc = GST_ELEMENT(gst_object_ref(ctx->webrtc));
    }
    pthread_mutex_unlock(&ctx->lock);
    if (rtc == NULL) {
        gst_webrtc_session_description_free(answer);
        return JNI_FALSE;
    }

    GstPromise *promise = gst_promise_new_with_change_func(
        on_remote_description_set_cb, ctx_ref(ctx), ctx_unref_notify);
    g_signal_emit_by_name(rtc, "set-remote-description", answer, promise);

    gst_webrtc_session_description_free(answer);
    gst_object_unref(rtc);
    drain_bus(ctx);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL Java_com_tafftracker_taffcam_RtcGstBridge_nativeAddRemoteIceCandidate(
    JNIEnv *env, jobject thiz, jlong handle, jint mline_index, jstring candidate_line) {
    (void)thiz;
    TaffGstCtx *ctx = (TaffGstCtx *)(uintptr_t)handle;
    if (ctx == NULL || mline_index < 0 || candidate_line == NULL ||
        atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        return JNI_FALSE;
    }

    jsize utf_len = (*env)->GetStringUTFLength(env, candidate_line);
    if (utf_len <= 0 || utf_len > TAFF_MAX_CANDIDATE_BYTES) {
        LOGE("remote ice candidate rejected due to length=%d", (int)utf_len);
        return JNI_FALSE;
    }

    const char *utf8 = (*env)->GetStringUTFChars(env, candidate_line, NULL);
    if (utf8 == NULL) {
        jni_clear_if_pending(env, "GetStringUTFChars-ice");
        return JNI_FALSE;
    }

    GstElement *rtc = NULL;
    pthread_mutex_lock(&ctx->lock);
    if (ctx->webrtc != NULL && !atomic_load_explicit(&ctx->stopping, memory_order_acquire)) {
        rtc = GST_ELEMENT(gst_object_ref(ctx->webrtc));
    }
    pthread_mutex_unlock(&ctx->lock);
    if (rtc == NULL) {
        (*env)->ReleaseStringUTFChars(env, candidate_line, utf8);
        return JNI_FALSE;
    }

    g_signal_emit_by_name(rtc, "add-ice-candidate", (guint)mline_index, utf8);
    (*env)->ReleaseStringUTFChars(env, candidate_line, utf8);
    gst_object_unref(rtc);
    drain_bus(ctx);
    return JNI_TRUE;
}

JNIEXPORT void JNICALL Java_com_tafftracker_taffcam_RtcGstBridge_nativeStopAndDestroy(
    JNIEnv *env, jobject thiz, jlong handle) {
    (void)env;
    (void)thiz;
    TaffGstCtx *ctx = (TaffGstCtx *)(uintptr_t)handle;
    if (ctx == NULL) {
        return;
    }
    teardown_ctx_pipeline(ctx);
    ctx_unref(ctx);
    LOGI("stopped and released webrtc pipeline");
}
