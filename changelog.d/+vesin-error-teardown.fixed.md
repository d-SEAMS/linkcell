A vesin error raised while its thread is being torn down, after the thread-local that holds the error text has been destroyed, returns a static message instead of panicking across the C boundary.
