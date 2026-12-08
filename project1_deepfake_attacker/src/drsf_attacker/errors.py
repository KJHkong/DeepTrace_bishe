class ModuleFailure(Exception):
    def __init__(self,code,message=None,*,field=None):
        super().__init__(message or code);self.code=code;self.field=field
