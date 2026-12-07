error_flag=False

def init_errors():
    global error_flag 
    error_flag=False

def stop_on_error():
    if error_flag:
        exit()

def info(name,message):
    print('   INFO: '+name+' - '+message)

def warning(name,message):
    print('WARNING: '+name+' - '+message)

def error(name,message,defer_stop=False):
    print('  ERROR: '+name+' - '+message)
    global error_flag
    if defer_stop:
        error_flag=True
    else:
        exit()
