package com.shealert.app

/**
 * Makes the phone's links match the server's list (POST /v1/links): a contact whose link is gone loses its
 * "App linked" badge, and the people who can alert this phone are exactly the server's, minus unlinks still owed.
 */
fun reconcileLinks(contacts: List<Contact>, sending: Set<String>, receiving: List<AlertSender>, pendingUnlinks: Set<String>): Pair<List<Contact>, List<AlertSender>> =
    contacts.map { if (it.linkedUid != null && it.linkedUid !in sending) it.copy(linkedUid = null) else it } to
        receiving.filterNot { it.uid in pendingUnlinks }

/** Links [contact] to the app [uid]; one app belongs to one contact, so any other contact with it loses it. */
fun linkContact(contacts: List<Contact>, contact: Contact, uid: String): List<Contact> = contacts.map {
    when {
        it == contact -> it.copy(linkedUid = uid)
        it.linkedUid == uid -> it.copy(linkedUid = null)
        else -> it
    }
}
