package com.tafftracker.taffcam

import android.content.Context
import android.content.SharedPreferences
import android.os.Build
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.security.keystore.StrongBoxUnavailableException
import com.tafftracker.taffcam.rtc.CertificatePin
import com.tafftracker.taffcam.rtc.PairingConstants
import com.tafftracker.taffcam.rtc.RtcProtocol
import java.math.BigInteger
import java.security.KeyPairGenerator
import java.security.KeyStore
import java.security.KeyStoreException
import java.security.PrivateKey
import java.security.ProviderException
import java.security.SecureRandom
import java.security.Signature
import java.security.interfaces.ECPublicKey
import java.security.spec.ECGenParameterSpec
import java.util.Base64

internal fun isValidDeviceId(id: String): Boolean {
    if (id.isEmpty() || id.length > PairingConstants.MAX_ID_BYTES) return false
    return id.all {
        it in 'A'..'Z' || it in 'a'..'z' || it in '0'..'9' || it == '.' || it == '_' || it == '-'
    }
}

/**
 * Snapshot of persisted pairing metadata. [toString] redacts all sensitive fields.
 */
class StoredPairing(
    val deviceId: String,
    certSha256: ByteArray,
    val wsEndpoint: String
) {
    private val certSha256Internal: ByteArray = certSha256.copyOf()

    init {
        require(isValidDeviceId(deviceId)) { "invalid device id" }
        require(certSha256Internal.size == PairingConstants.CERT_SHA256_BYTES) {
            "invalid cert_sha256 length"
        }
        require(parseWsEndpoint(wsEndpoint) != null) { "invalid ws_endpoint" }
    }

    fun certSha256Bytes(): ByteArray = certSha256Internal.copyOf()

    fun certPin(): CertificatePin = CertificatePin(certSha256Internal)

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is StoredPairing) return false
        return deviceId == other.deviceId &&
            CertificatePin.constantTimeEquals(certSha256Internal, other.certSha256Internal) &&
            wsEndpoint == other.wsEndpoint
    }

    override fun hashCode(): Int {
        var result = deviceId.hashCode()
        result = 31 * result + certSha256Internal.contentHashCode()
        result = 31 * result + wsEndpoint.hashCode()
        return result
    }

    override fun toString(): String =
        "StoredPairing(deviceId=[redacted], certSha256=[redacted 32B], wsEndpoint=[redacted])"
}

/**
 * Manages the phone's ECDSA P-256 identity keypair in `AndroidKeyStore` (with optional
 * StrongBox backing on API 28+ and silent fallback on older hardware) plus private
 * pairing persistence in `MODE_PRIVATE` [SharedPreferences].
 *
 * Neither logs nor [toString] ever emit device IDs, certificate pins, endpoints, or keys.
 */
class RtcKeystore(
    context: Context,
    private val keyAlias: String = DEFAULT_KEY_ALIAS,
    prefsName: String = DEFAULT_PREFS_NAME
) {
    private val prefs: SharedPreferences =
        context.applicationContext.getSharedPreferences(prefsName, Context.MODE_PRIVATE)
    private val secureRandom = SecureRandom()

    init {
        require(keyAlias.isNotBlank()) { "key alias must not be blank" }
    }

    @Synchronized
    fun getOrCreateDeviceId(): String {
        val existing = prefs.getString(KEY_DEVICE_ID, null)
        if (existing != null && isValidDeviceId(existing)) {
            return existing
        }
        val randomBytes = ByteArray(DEVICE_ID_RANDOM_BYTES)
        secureRandom.nextBytes(randomBytes)
        val generated = bytesToLowerHex(randomBytes)
        check(prefs.edit().putString(KEY_DEVICE_ID, generated).commit()) {
            redactedError("failed to persist device id")
        }
        return generated
    }

    @Synchronized
    fun hasPairing(): Boolean = loadPairing() != null

    @Synchronized
    fun pinnedCertSha256(): ByteArray? {
        val raw = prefs.getString(KEY_CERT_SHA256, null) ?: return null
        return decodeCanonicalBase64Url32(raw)
    }

    @Synchronized
    fun pinnedCertPin(): CertificatePin? = pinnedCertSha256()?.let(::CertificatePin)

    @Synchronized
    fun lastWsEndpoint(): String? {
        val raw = prefs.getString(KEY_WS_ENDPOINT, null) ?: return null
        return if (parseWsEndpoint(raw) != null) raw else null
    }

    @Synchronized
    fun loadPairing(): StoredPairing? {
        val deviceId = prefs.getString(KEY_DEVICE_ID, null) ?: return null
        if (!isValidDeviceId(deviceId)) return null
        val certSha256 = pinnedCertSha256() ?: return null
        val endpoint = lastWsEndpoint() ?: return null
        return StoredPairing(
            deviceId = deviceId,
            certSha256 = certSha256,
            wsEndpoint = endpoint
        )
    }

    @Synchronized
    fun savePairing(certSha256: ByteArray, wsEndpoint: String): StoredPairing {
        require(certSha256.size == PairingConstants.CERT_SHA256_BYTES) {
            redactedError("cert_sha256 must be ${PairingConstants.CERT_SHA256_BYTES} bytes")
        }
        require(parseWsEndpoint(wsEndpoint) != null) {
            redactedError("invalid ws_endpoint")
        }
        val deviceId = getOrCreateDeviceId()
        val encodedPin = Base64.getUrlEncoder().withoutPadding().encodeToString(certSha256)
        check(
            prefs.edit()
                .putString(KEY_DEVICE_ID, deviceId)
                .putString(KEY_CERT_SHA256, encodedPin)
                .putString(KEY_WS_ENDPOINT, wsEndpoint)
                .commit()
        ) {
            redactedError("failed to persist pairing state")
        }
        return StoredPairing(deviceId = deviceId, certSha256 = certSha256, wsEndpoint = wsEndpoint)
    }

    @Synchronized
    fun updateLastWsEndpoint(wsEndpoint: String) {
        require(parseWsEndpoint(wsEndpoint) != null) {
            redactedError("invalid ws_endpoint")
        }
        check(pinnedCertSha256() != null) {
            redactedError("cannot update endpoint without an existing pairing")
        }
        check(prefs.edit().putString(KEY_WS_ENDPOINT, wsEndpoint).commit()) {
            redactedError("failed to update pairing endpoint")
        }
    }

    @Synchronized
    fun ensureIdentityKey() {
        val keyStore = openKeyStore()
        if (hasValidEcKey(keyStore)) {
            return
        }
        if (keyStore.containsAlias(keyAlias)) {
            keyStore.deleteEntry(keyAlias)
        }
        generateIdentityKey()
    }

    /**
     * Exports the identity public key in exact 65-byte uncompressed SEC1 P-256 form:
     * `0x04 || X[32] || Y[32]`.
     */
    @Synchronized
    fun exportUncompressedPublicKey(): ByteArray {
        var keyStore = openKeyStore()
        if (!hasValidEcKey(keyStore)) {
            if (keyStore.containsAlias(keyAlias)) {
                keyStore.deleteEntry(keyAlias)
            }
            generateIdentityKey()
            keyStore = openKeyStore()
        }
        val cert = keyStore.getCertificate(keyAlias)
            ?: throw IllegalStateException(redactedError("identity certificate unavailable"))
        val ecKey = cert.publicKey as? ECPublicKey
            ?: throw IllegalStateException(redactedError("identity public key is not EC"))
        return ecPointToUncompressedP256(ecKey.w.affineX, ecKey.w.affineY)
    }

    /**
     * Signs [message] using `SHA256withECDSA`, returning ASN.1 DER bytes matching Rust's
     * `ring::signature::ECDSA_P256_SHA256_ASN1`.
     */
    @Synchronized
    fun sign(message: ByteArray): ByteArray {
        val keyStore = openKeyStore()
        if (!hasValidEcKey(keyStore)) {
            throw IllegalStateException(redactedError("identity key not initialized"))
        }
        val privateKey = keyStore.getKey(keyAlias, null) as? PrivateKey
            ?: throw IllegalStateException(redactedError("identity private key unavailable"))
        val der = Signature.getInstance(SIGNATURE_ALGORITHM).run {
            initSign(privateKey)
            update(message)
            sign()
        }
        if (der.isEmpty() || der.size > PairingConstants.MAX_DER_SIGNATURE_BYTES) {
            throw IllegalStateException(redactedError("unexpected ECDSA DER signature length"))
        }
        return der
    }

    /**
     * Clears persisted pairing metadata and deletes the Keystore identity key alias.
     * Clears preferences even if alias deletion throws, then surfaces a redacted error.
     */
    @Synchronized
    fun forgetPairing() {
        var keystoreFailure: Throwable? = null
        try {
            val keyStore = openKeyStore()
            if (keyStore.containsAlias(keyAlias)) {
                keyStore.deleteEntry(keyAlias)
            }
        } catch (t: KeyStoreException) {
            keystoreFailure = t
        } catch (t: ProviderException) {
            keystoreFailure = t
        } catch (t: RuntimeException) {
            keystoreFailure = t
        }
        val cleared = prefs.edit().clear().commit()
        if (keystoreFailure != null) {
            throw IllegalStateException(redactedError("failed to delete identity key"))
        }
        if (!cleared) {
            throw IllegalStateException(redactedError("failed to clear pairing preferences"))
        }
    }

    override fun toString(): String =
        "RtcKeystore(hasPairing=${runCatching { hasPairing() }.getOrDefault(false)})"

    private fun openKeyStore(): KeyStore =
        KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }

    private fun hasValidEcKey(keyStore: KeyStore): Boolean {
        if (!keyStore.containsAlias(keyAlias)) return false
        val cert = runCatching { keyStore.getCertificate(keyAlias) }.getOrNull() ?: return false
        val ecKey = cert.publicKey as? ECPublicKey ?: return false
        val key = runCatching { keyStore.getKey(keyAlias, null) }.getOrNull() ?: return false
        if (key !is PrivateKey) return false
        return runCatching { ecPointToUncompressedP256(ecKey.w.affineX, ecKey.w.affineY) }.isSuccess
    }

    private fun generateIdentityKey() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            if (StrongBoxKeyGen.tryGenerate(keyAlias)) {
                return
            }
        }
        generateWithKeystore(keyAlias)
    }

    private object StrongBoxKeyGen {
        fun tryGenerate(alias: String): Boolean {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) return false
            val generator = KeyPairGenerator.getInstance(
                KeyProperties.KEY_ALGORITHM_EC,
                ANDROID_KEYSTORE
            )
            val spec = KeyGenParameterSpec.Builder(alias, KeyProperties.PURPOSE_SIGN)
                .setDigests(KeyProperties.DIGEST_SHA256)
                .setAlgorithmParameterSpec(ECGenParameterSpec(P256_CURVE_NAME))
                .setIsStrongBoxBacked(true)
                .build()
            return try {
                generator.initialize(spec)
                generator.generateKeyPair()
                true
            } catch (_: StrongBoxUnavailableException) {
                false
            } catch (_: ProviderException) {
                // Some OEM API 28-29 StrongBox HALs throw ProviderException instead of
                // StrongBoxUnavailableException; fall back to TEE/software keystore.
                false
            }
        }
    }

    private fun generateWithKeystore(alias: String) {
        val generator = KeyPairGenerator.getInstance(
            KeyProperties.KEY_ALGORITHM_EC,
            ANDROID_KEYSTORE
        )
        val spec = KeyGenParameterSpec.Builder(alias, KeyProperties.PURPOSE_SIGN)
            .setDigests(KeyProperties.DIGEST_SHA256)
            .setAlgorithmParameterSpec(ECGenParameterSpec(P256_CURVE_NAME))
            .build()
        generator.initialize(spec)
        generator.generateKeyPair()
    }

    companion object {
        const val DEFAULT_KEY_ALIAS: String = "taffcam_rtc_identity_p256_v1"
        const val DEFAULT_PREFS_NAME: String = "taffcam_rtc_pairing_prefs"

        private const val ANDROID_KEYSTORE = "AndroidKeyStore"
        private const val P256_CURVE_NAME = "secp256r1"
        private const val SIGNATURE_ALGORITHM = "SHA256withECDSA"
        private const val DEVICE_ID_RANDOM_BYTES = 16
        private const val KEY_DEVICE_ID = "device_id"
        private const val KEY_CERT_SHA256 = "cert_sha256"
        private const val KEY_WS_ENDPOINT = "ws_endpoint"
        private const val P256_COORD_BYTES = 32
        private const val CERT_SHA256_B64URL_LEN = 43
        private const val HEX_CHARS = "0123456789abcdef"

        internal fun ecPointToUncompressedP256(x: BigInteger, y: BigInteger): ByteArray {
            val out = ByteArray(PairingConstants.P256_PUBLIC_KEY_BYTES)
            out[0] = 0x04
            writeFixedUnsigned32(x, out, 1)
            writeFixedUnsigned32(y, out, 1 + P256_COORD_BYTES)
            return out
        }

        private fun writeFixedUnsigned32(value: BigInteger, dest: ByteArray, destOffset: Int) {
            if (value.signum() < 0) {
                throw IllegalStateException(redactedError("invalid negative EC coordinate"))
            }
            val raw = value.toByteArray()
            when {
                raw.size == P256_COORD_BYTES -> {
                    raw.copyInto(dest, destinationOffset = destOffset)
                }
                raw.size == P256_COORD_BYTES + 1 && raw[0] == 0.toByte() -> {
                    raw.copyInto(dest, destinationOffset = destOffset, startIndex = 1, endIndex = raw.size)
                }
                raw.size < P256_COORD_BYTES -> {
                    val pad = P256_COORD_BYTES - raw.size
                    raw.copyInto(dest, destinationOffset = destOffset + pad)
                }
                else -> {
                    throw IllegalStateException(redactedError("invalid EC coordinate size"))
                }
            }
        }

        private fun decodeCanonicalBase64Url32(text: String): ByteArray? {
            if (text.length != CERT_SHA256_B64URL_LEN || text.indexOf('=') >= 0) return null
            val decoded = try {
                Base64.getUrlDecoder().decode(text)
            } catch (_: IllegalArgumentException) {
                return null
            }
            if (decoded.size != PairingConstants.CERT_SHA256_BYTES) return null
            val canonical = Base64.getUrlEncoder().withoutPadding().encodeToString(decoded)
            return if (canonical == text) decoded else null
        }

        private fun bytesToLowerHex(bytes: ByteArray): String {
            val chars = CharArray(bytes.size * 2)
            for (i in bytes.indices) {
                val v = bytes[i].toInt() and 0xFF
                chars[i * 2] = HEX_CHARS[v ushr 4]
                chars[i * 2 + 1] = HEX_CHARS[v and 0x0F]
            }
            return String(chars)
        }

        private fun redactedError(message: String): String = RtcProtocol.redactErrorText(message)
    }
}
