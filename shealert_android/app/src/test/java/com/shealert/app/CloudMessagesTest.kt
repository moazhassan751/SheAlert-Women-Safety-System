package com.shealert.app

import com.google.firebase.FirebaseNetworkException
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.IOException
import java.util.concurrent.ExecutionException
import java.util.concurrent.TimeoutException

/** Sign-in problems caused by the network must read "no internet", not "sign-in failed". */
class CloudMessagesTest {
    @Test fun firebaseNetworkErrorIsNoInternet() =
        assertEquals("no internet", Cloud.signInMessage(ExecutionException(FirebaseNetworkException("offline"))))

    @Test fun timeoutIsNoInternet() = assertEquals("no internet", Cloud.signInMessage(TimeoutException()))

    @Test fun wrappedIoErrorIsNoInternet() = assertEquals("no internet", Cloud.signInMessage(RuntimeException(IOException("x"))))

    @Test fun otherErrorsAreSignInFailures() = assertEquals("sign-in failed", Cloud.signInMessage(IllegalStateException("disabled")))
}
