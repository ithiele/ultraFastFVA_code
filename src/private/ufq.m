function s = ufq(s)
s = ['"' strrep(char(s), '"', '\"') '"'];
end
